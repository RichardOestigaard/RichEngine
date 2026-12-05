import contextlib
import dataclasses
import errno
import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from huggingface_hub.errors import IncompleteSnapshotError
from huggingface_hub.utils import httpx

from dev.tests import fixture_files
from dev.tests.installer_fixtures import (
    DENSE,
    DRAFT_COMMIT,
    MODEL,
    MOE,
    PROCESSOR,
    FakeHub,
    cached_snapshot,
    draft_dir,
    fake_hub,
    http_error,
    mlx_target,
    pins,
    selection,
    text_config,
)
from install import assembly, families, gguf, hub, legacy, models, upstream
from install import gc as hub_gc


class UpstreamTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "hub"

    @staticmethod
    def prepare(chosen):
        """upstream.prepare's output and warnings."""
        with (
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()) as warnings,
        ):
            upstream.prepare(chosen)
        return output.getvalue(), warnings.getvalue()

    def test_every_family_names_its_own_draft_repository(self):
        repos = [family.draft.repo for family in families.FAMILIES if family.draft]
        for repo in repos:
            with self.subTest(repo=repo):
                self.assertEqual(models.validate_repo_id(repo), repo)
        self.assertEqual(len(set(repos)), len(repos))

    def test_family_is_identified_by_architecture_not_name(self):
        for family in families.FAMILIES:
            self.assertIs(
                families.family_for({"text_config": text_config(family)}), family
            )
        # A differing field is another architecture, whatever the repository is called.
        for changes in (
            {"num_hidden_layers": 48},
            {"max_position_embeddings": 131072},
            {"vocab_size": 151936},
            {"head_dim": 128},
            {"model_type": "qwen3_moe"},
            {"num_experts": 128},
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(
                    models.ModelError, "no supported model has this architecture"
                ),
            ):
                family = MOE if "num_experts" in changes else DENSE
                families.family_for({"text_config": text_config(family, **changes)})
        with self.assertRaises(models.ModelError):
            families.family_for({"hidden_size": 5120})

    def test_a_stated_discriminator_beats_the_name_hint(self):
        # Ornith-1.5-35B-A3B's config states router_aux_loss_coef 0.0; a
        # repository named for Qwen3.6 does not make it one.
        ornith = families.named("Ornith-1.5-35B-A3B")
        config = {"text_config": text_config(ornith)}
        self.assertIs(
            families.family_for(config, name="someone/Qwen3.6-35B-A3B-GGUF"),
            ornith,
        )
        self.assertIs(
            families.family_for(config, name="someone/Ornith-1.5-35B-A3B"), ornith
        )

    def test_the_name_hint_supplies_the_fields_a_config_omits(self):
        # A GGUF states no router_aux_loss_coef; the name resolves which of
        # the MoE geometry's two families the model is.
        ornith = families.named("Ornith-1.5-35B-A3B")
        config = {"text_config": text_config(MOE)}
        self.assertIs(families.family_for(config), MOE)
        self.assertIs(
            families.family_for(
                config, name="ornith-ai/Ornith-1.5-35B-A3B-GGUF f.gguf"
            ),
            ornith,
        )
        self.assertIs(families.family_for(config, name="someone/Qwen3.6-35B-A3B"), MOE)

    def test_the_name_hint_matches_whole_tokens_only(self):
        # A name embedding a family's name inside another word names no family.
        config = {"text_config": text_config(DENSE)}
        for name in ("someone/NotBonsai-2-27B", "someone/Qwen3.8-27BX"):
            with self.subTest(name=name):
                self.assertIs(families.family_for(config, name=name), DENSE)
        # A config stating a field no signature requires changes nothing:
        # the strict match still resolves it.
        extended = text_config(DENSE, partial_rotary_factor=0.25)
        self.assertIs(
            families.family_for(
                {"text_config": extended}, name="someone/NotBonsai-2-27B"
            ),
            DENSE,
        )

    def test_an_unstated_signature_field_does_not_disqualify(self):
        # A config stating fields beyond the signature still resolves:
        # the signature is a subset match, not an equality — a stock
        # Qwen3.8 config declaring an MTP layer count (the GGUF
        # metadata's num_nextn_predict_layers spelling) resolves.
        config = {"text_config": text_config(DENSE, num_nextn_predict_layers=1)}
        self.assertEqual(
            families.family_for(config, name="someone/Qwen3.8-27B").name,
            "Qwen3.8-27B",
        )

    def test_an_unstated_field_resolves_bare(self):
        # Bare resolution agrees: extra stated fields are ignored when
        # every signature field matches.
        config = {"text_config": text_config(DENSE, num_nextn_predict_layers=1)}
        self.assertEqual(families.family_for(config).name, "Qwen3.8-27B")

    def test_the_runtimes_family_table_matches_the_installers(self):
        # The ModelRegistry family rows (registerModelFamily calls in
        # runtime/model/families/*.mm, what kModelFamilies was) resolve
        # model.json's family; a family one table names and the other does
        # not fails at serve. Rows may additionally name a retired family
        # (a Legacy alias comment): existing packages still resolve, but
        # the installer must not offer them — so extra rows are allowed
        # only when they carry the alias marker.
        families_dir = Path(__file__).resolve().parents[2] / "runtime/model/families"
        source = "\n".join(
            source_path.read_text() for source_path in sorted(families_dir.glob("*.mm"))
        )
        rows = re.findall(
            r'^\s*registerModelFamily\(\s*\{.*?\.name\s*=\s*"([^"]+)".*?'
            r'\.modelType\s*=\s*"([^"]+)"',
            source,
            re.MULTILINE | re.DOTALL,
        )
        table = {name: model_type for name, model_type in rows}
        installer = {
            family.name: dict(family.signature)["model_type"]
            for family in families.FAMILIES
        }
        legacy_names = set(
            re.findall(r'// Legacy alias[^}]*\.name\s*=\s*"([^"]+)"', source)
        )
        extra = set(table) - set(installer)
        self.assertLessEqual(extra, legacy_names)
        self.assertEqual(
            {name: table[name] for name in set(table) - legacy_names},
            installer,
        )
        # An alias row must resolve to the same model_type its
        # LEGACY_NAMES target serves — a typo'd type here fails at load
        # the same as a missing row.
        for alias, target in families.LEGACY_NAMES.items():
            self.assertIn(alias, table)
            self.assertEqual(table[alias], installer[target])

    def test_gemma4_family_matches_its_published_configurations(self):
        # The text_config of google/gemma-4-26B-A4B-it's config.json, and
        # z-lab/gemma-4-26B-A4B-it-DFlash's whole config.json, as published.
        family = families.named("Gemma4-26B-A4B")
        text = {
            "model_type": "gemma4_text",
            "hidden_size": 2816,
            "num_hidden_layers": 30,
            "vocab_size": 262144,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 2,
            "head_dim": 256,
            "global_head_dim": 512,
            "intermediate_size": 2112,
            "num_experts": 128,
            "top_k_experts": 8,
            "moe_intermediate_size": 704,
            "enable_moe_block": True,
            "sliding_window": 1024,
            "num_kv_shared_layers": 0,
            "attention_k_eq_v": True,
            "attention_bias": False,
            "final_logit_softcapping": 30.0,
            "tie_word_embeddings": True,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-06,
            "hidden_activation": "gelu_pytorch_tanh",
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                },
            },
            "layer_types": [
                "full_attention" if i % 6 == 5 else "sliding_attention"
                for i in range(30)
            ],
        }
        self.assertIs(
            families.family_for({"model_type": "gemma4", "text_config": text}),
            family,
        )
        draft = {
            "architectures": ["DFlashDraftModel"],
            "model_type": "qwen3",
            "block_size": 16,
            "dflash_config": {
                "mask_token_id": 4,
                "target_layer_ids": [1, 6, 11, 17, 22, 27],
            },
            "final_logit_softcapping": 30.0,
            "head_dim": 128,
            "hidden_act": "silu",
            "hidden_size": 2816,
            "intermediate_size": 5632,
            "layer_types": ["sliding_attention"] * 4 + ["full_attention"],
            "max_position_embeddings": 262144,
            "num_attention_heads": 32,
            "num_hidden_layers": 5,
            "num_key_value_heads": 8,
            "num_target_layers": 30,
            "rms_norm_eps": 1e-06,
            "sliding_window": 2048,
            "tie_word_embeddings": False,
            "use_sliding_window": True,
            "vocab_size": 262144,
            "rope_theta": 1000000,
            "attention_bias": False,
        }
        self.assertEqual(
            [
                key
                for key, expected in family.draft.signature
                if not upstream._same(upstream._config_value(draft, key), expected)
            ],
            [],
        )
        # The draft check runs end to end on the same configuration.
        root = self.root / "draft-repo"
        root.mkdir()
        (root / "config.json").write_text(json.dumps(draft))
        (root / "model.safetensors").write_bytes(b"draft")
        repo = hub.Repository.local_directory(root)
        self.assertEqual(
            sorted(upstream._draft_files(repo, family)),
            ["draft/config.json", "draft/model.safetensors"],
        )

    def test_bolt_gguf_draft_files(self):
        family = families.named("Nemotron-3.5-Bolt-74B-A9B")
        root = self.root / "bolt-draft-repo"
        root.mkdir()
        (root / "lilicorr.gguf").write_bytes(b"GGUF")
        repo = hub.Repository.local_directory(root)
        self.assertEqual(
            sorted(upstream._draft_files(repo, family)),
            ["draft/lilicorr.gguf"],
        )

    def test_diffusiongemma_family_is_disabled(self):
        # DiffusionGemma is disabled for v1.0.0 (docs/diffusion_issue.md):
        # its family file sits loader-skipped as _diffusiongemma-26b-a4b.json,
        # so neither name nor config resolves a family. Re-enable restores
        # the published-configuration check this replaces.
        self.assertIsNone(families.named("DiffusionGemma-26B-A4B"))
        text = {
            "model_type": "diffusion_gemma_text",
            "hidden_size": 2816,
            "num_hidden_layers": 30,
            "vocab_size": 262144,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 2,
            "head_dim": 256,
            "global_head_dim": 512,
            "intermediate_size": 2112,
            "num_experts": 128,
            "top_k_experts": 8,
            "moe_intermediate_size": 704,
            "sliding_window": 1024,
            "use_bidirectional_attention": "vision",
            "attention_bias": False,
            "final_logit_softcapping": 30.0,
            "tie_word_embeddings": True,
            "max_position_embeddings": 262144,
            "rms_norm_eps": 1e-06,
            "hidden_activation": "gelu_pytorch_tanh",
            "rope_parameters": {
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {
                    "rope_theta": 10000.0,
                    "rope_type": "default",
                },
            },
            "layer_types": [
                "full_attention" if i % 6 == 5 else "sliding_attention"
                for i in range(30)
            ],
        }
        config = {
            "model_type": "diffusion_gemma",
            "canvas_length": 256,
            "text_config": text,
        }
        with self.assertRaises(models.ModelError):
            families.family_for(config)

    def test_gguf_selection_is_exact_and_ignores_subfolders(self):
        files = {
            "Qwen3.8-27B-UD-Q4_K_M.gguf",
            "Qwen3.8-27B-Q4_0.gguf",
            "Qwen3.8-27B-Q8_0.gguf",
            "MTP/mtp-Qwen3.8-27B-Q4_0.gguf",
            "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf",
            "mmproj-F16.gguf",
            "mmproj-BF16.gguf",
        }
        self.assertEqual(
            upstream.select_gguf(files, "UD-Q4_K_M"),
            ("Qwen3.8-27B-UD-Q4_K_M.gguf", False),
        )
        self.assertEqual(
            upstream.select_gguf(files, "q4_0"), ("Qwen3.8-27B-Q4_0.gguf", False)
        )
        # Q4_K_M names the plain file; without one, the one file ending so,
        # which the caller reports, and never one of several.
        both = files | {"Qwen3.8-27B-Q4_K_M.gguf"}
        self.assertEqual(
            upstream.select_gguf(both, "Q4_K_M"), ("Qwen3.8-27B-Q4_K_M.gguf", False)
        )
        self.assertEqual(
            upstream.select_gguf(files, "Q4_K_M"),
            ("Qwen3.8-27B-UD-Q4_K_M.gguf", True),
        )
        with self.assertRaisesRegex(
            models.ModelError,
            "no single GGUF matches :Q4_K_M .*Qwen3.8-27B-UD-Q4_K_M.gguf, "
            "Qwen3.8-27B-XL-Q4_K_M.gguf",
        ):
            upstream.select_gguf(files | {"Qwen3.8-27B-XL-Q4_K_M.gguf"}, "Q4_K_M")
        # A projector is never a target, however its publisher names it.
        self.assertEqual(
            upstream.select_gguf({"Model-PQ2_0.gguf", "Model-mmproj-BF16.gguf"}, None),
            ("Model-PQ2_0.gguf", False),
        )
        # A repository of one GGUF has no shared name to strip, and needs no
        # variant.
        for variant in ("UD-Q4_K_M", "Q4_K_M", None):
            self.assertEqual(
                upstream.select_gguf({"Qwen3.8-27B-UD-Q4_K_M.gguf"}, variant),
                ("Qwen3.8-27B-UD-Q4_K_M.gguf", False),
            )
        for variant in (None, "Q4", "BF16", "missing"):
            with (
                self.subTest(variant=variant),
                self.assertRaisesRegex(models.ModelError, "Qwen3.8-27B-Q8_0.gguf"),
            ):
                upstream.select_gguf(files, variant)
        # The native loader finds a target by its .gguf extension alone.
        for variant in ("Q4_K_M", None):
            with (
                self.subTest(variant=variant),
                self.assertRaisesRegex(models.ModelError, "repository root: none"),
            ):
                upstream.select_gguf({"Qwen3.8-27B-Q4_K_M.GGUF"}, variant)

    def test_gguf_selection_ignores_draft_and_mtp_files(self):
        # ggml-org's Nemotron repository ships the family's drafts and MTP
        # heads as root GGUFs beside the targets; none is ever the target.
        files = {
            "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16.gguf",
            "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf",
            "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf",
            "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q8_0.gguf",
            "dflash-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf",
            "dspark-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf",
            "mtp-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16.gguf",
            "mtp-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf",
            "mtp-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q8_0.gguf",
        }
        for variant in ("NVFP4", "Q4_0", "Q8_0", "BF16"):
            with self.subTest(variant=variant):
                self.assertEqual(
                    upstream.select_gguf(files, variant),
                    (
                        f"NVIDIA-Nemotron-3.5-Lightning-30B-A3B-{variant}.gguf",
                        False,
                    ),
                )
        # No variant still asks for one rather than picking a draft.
        with self.assertRaisesRegex(models.ModelError, "select a GGUF"):
            upstream.select_gguf(files, None)

    def _qwen4exp_header(self, name, embedded):
        """A minimal qwen4exp GGUF header: 40 trunk layers, with the NextN
        block embedded (block_count 41, its tensor at blk.40) or without."""
        values = {
            "general.architecture": "qwen4exp",
            "qwen4exp.block_count": 41 if embedded else 40,
        }
        tensors = []
        if embedded:
            values["qwen4exp.nextn_predict_layers"] = 1
            tensors.append(("blk.40.nextn.eh_proj.weight", [256], 2, b""))
        path = fixture_files.write_gguf(self.root / name, values, tensors)
        return gguf.Metadata(path, tensors=True)

    def _sidecar_repository(self, files, sidecar_nextn=True, hc_type=8):
        """A repository stub listing files, whose open reads the one sidecar
        GGUF header written under the test root: the NextN tensor and the
        hyper down+inject tensors in hc_type (8 Q8_0, 2 Q4_0)."""
        values = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 41}
        tensors = []
        if sidecar_nextn:
            tensors.append(("blk.40.nextn.eh_proj.weight", [256], 2, b""))
        for stem in ("hc_attn", "hc_ffn"):
            tensors.append((f"blk.40.{stem}_down_inject.weight", [256], hc_type, b""))
        sidecar = fixture_files.write_gguf(self.root / "sidecar.gguf", values, tensors)
        return SimpleNamespace(
            name="ggml-org/Qwen4-35B-A3B-GGUF",
            files=set(files),
            open=lambda name: sidecar.open("rb"),
        )

    def test_mtp_sidecar_selection(self):
        family = families.named("Qwen4-35B-A3B")
        sidecars = {
            "mtp-Qwen4-35B-A3B-BF16.gguf",
            "mtp-Qwen4-35B-A3B-Q4_0.gguf",
            "mtp-Qwen4-35B-A3B-Q8_0.gguf",
        }
        targets = {"Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"} | sidecars
        # The exact quant wins where the repository ships it.
        repo = self._sidecar_repository(targets)
        header = self._qwen4exp_header("plain.gguf", embedded=False)
        self.assertEqual(
            upstream._mtp_sidecar(repo, header, family, "Qwen4-35B-A3B-Q8_0.gguf"),
            "mtp-Qwen4-35B-A3B-Q8_0.gguf",
        )
        # Without an exact match the preference order stands in: Q8_0 before
        # Q4_0 before BF16.
        self.assertEqual(
            upstream._mtp_sidecar(repo, header, family, "Qwen4-35B-A3B-Q4_K_M.gguf"),
            "mtp-Qwen4-35B-A3B-Q8_0.gguf",
        )
        q4_only = self._sidecar_repository({"mtp-Qwen4-35B-A3B-Q4_0.gguf"})
        self.assertEqual(
            upstream._mtp_sidecar(q4_only, header, family, "Qwen4-35B-A3B-Q4_K_M.gguf"),
            "mtp-Qwen4-35B-A3B-Q4_0.gguf",
        )
        # The embedded block is preferred wherever the target carries it.
        embedded = self._qwen4exp_header("embedded.gguf", embedded=True)
        self.assertIsNone(
            upstream._mtp_sidecar(repo, embedded, family, "Qwen4-35B-A3B-Q4_K_M.gguf")
        )
        # A family with a checkpoint draft (Flash-Next's DFlash2) never takes
        # a sidecar, nor does a repository that ships none, nor a sidecar
        # whose header carries no NextN block at the trunk end.
        flash = families.named("Qwen3.8-Flash-Next")
        self.assertIsNone(
            upstream._mtp_sidecar(repo, header, flash, "Qwen4-35B-A3B-Q4_K_M.gguf")
        )
        warnings = io.StringIO()
        with contextlib.redirect_stderr(warnings):
            self.assertIsNone(
                upstream._mtp_sidecar(
                    self._sidecar_repository(set()),
                    header,
                    family,
                    "Qwen4-35B-A3B-Q4_K_M.gguf",
                )
            )
            self.assertIsNone(
                upstream._mtp_sidecar(
                    self._sidecar_repository(targets, sidecar_nextn=False),
                    header,
                    family,
                    "Qwen4-35B-A3B-Q4_K_M.gguf",
                )
            )
            # The planner dequantizes the hyper injection rows of Q8_0/Q4_K
            # tensors alone: a Q4_0 sidecar is refused at install rather
            # than failing the serve.
            self.assertIsNone(
                upstream._mtp_sidecar(
                    self._sidecar_repository(
                        {"mtp-Qwen4-35B-A3B-Q4_0.gguf"}, hc_type=2
                    ),
                    header,
                    family,
                    "Qwen4-35B-A3B-Q4_K_M.gguf",
                )
            )
        self.assertIn("no MTP sidecar", warnings.getvalue())
        self.assertEqual(warnings.getvalue().count("no usable MTP sidecar"), 2)

    def test_nariq_gguf_selection(self):
        files = {
            "Qwen3.8-27B-NariQ-2.5bpw.gguf",
            "Qwen3.8-27B-NariQ-3.0bpw.gguf",
            "Qwen3.8-27B-NariQ-mmproj-BF16.gguf",
        }
        for variant in ("2.5bpw", "3.0bpw"):
            with self.subTest(variant=variant):
                self.assertEqual(
                    upstream.select_gguf(files, variant),
                    (f"Qwen3.8-27B-NariQ-{variant}.gguf", False),
                )
        with self.assertRaisesRegex(models.ModelError, "select a GGUF"):
            upstream.select_gguf(files, None)

    def test_gguf_selection_reads_dot_variants(self):
        # mradermacher's repositories name quants MODEL.QUANT.gguf, and the
        # imatrix builds MODEL.i1-QUANT.gguf beside a *.imatrix.gguf data
        # file that is never a target.
        files = {
            "Ornith-1.5-9B-OBLITERATED.Q4_K_M.gguf",
            "Ornith-1.5-9B-OBLITERATED.Q8_0.gguf",
            "Ornith-1.5-9B-OBLITERATED.mmproj-f16.gguf",
        }
        self.assertEqual(
            upstream.select_gguf(files, "Q4_K_M"),
            ("Ornith-1.5-9B-OBLITERATED.Q4_K_M.gguf", False),
        )
        i1 = {
            "Cyber-Ornith-1.5-9B-OBLITERATED.i1-IQ4_XS.gguf",
            "Cyber-Ornith-1.5-9B-OBLITERATED.i1-Q4_K_M.gguf",
            "Cyber-Ornith-1.5-9B-OBLITERATED.i1-Q6_K.gguf",
            "Cyber-Ornith-1.5-9B-OBLITERATED.imatrix.gguf",
        }
        # The shared .i1 infix resolves exactly, with nothing reported.
        self.assertEqual(
            upstream.select_gguf(i1, "Q4_K_M"),
            ("Cyber-Ornith-1.5-9B-OBLITERATED.i1-Q4_K_M.gguf", False),
        )
        self.assertEqual(
            upstream.select_gguf(i1, "i1-Q4_K_M"),
            ("Cyber-Ornith-1.5-9B-OBLITERATED.i1-Q4_K_M.gguf", True),
        )
        # The imatrix data file is no candidate: it cannot default and no
        # :imatrix variant selects it.
        self.assertEqual(
            upstream.select_gguf({"Model-Q4_K_M.gguf", "Model.imatrix.gguf"}, None),
            ("Model-Q4_K_M.gguf", False),
        )
        for variant in (None, "imatrix"):
            with (
                self.subTest(variant=variant),
                self.assertRaisesRegex(models.ModelError, "repository root: none"),
            ):
                upstream.select_gguf({"Model.imatrix.gguf"}, variant)

    def test_qad_is_the_default_variant(self):
        files = {
            "LFM2.5-2.6B-MXFP4.gguf",
            "LFM2.5-2.6B-Q4_K_M.gguf",
            "LFM2.5-2.6B-Q8_0.gguf",
            "LFM2.5-2.6B-QAD-Q4_0.gguf",
        }
        # Without :VARIANT, the QAD build wins over every plain quant.
        self.assertEqual(
            upstream.select_gguf(files, None), ("LFM2.5-2.6B-QAD-Q4_0.gguf", False)
        )
        # An explicit variant resolves untouched.
        self.assertEqual(
            upstream.select_gguf(files, "Q4_K_M"),
            ("LFM2.5-2.6B-Q4_K_M.gguf", False),
        )
        # Of several QAD builds QAD-Q4_0 is preferred; one of another kind
        # still defaults, and several without it stay ambiguous.
        several = files | {"LFM2.5-2.6B-QAD-Q8_0.gguf"}
        self.assertEqual(
            upstream.select_gguf(several, None), ("LFM2.5-2.6B-QAD-Q4_0.gguf", False)
        )
        self.assertEqual(
            upstream.select_gguf(
                {"Model-QAD-Q8_0.gguf", "Model-Q4_K_M.gguf"}, None
            ),
            ("Model-QAD-Q8_0.gguf", False),
        )
        with self.assertRaisesRegex(models.ModelError, "select a GGUF"):
            upstream.select_gguf(
                {"Model-QAD-Q8_0.gguf", "Model-QAD-F16.gguf", "Model-Q4_K_M.gguf"},
                None,
            )

    def test_architecture_is_checked_before_weight_downloads(self):
        fake = FakeHub(self, self.cache)
        fake.publish(
            "someone/renamed-27b",
            "a" * 40,
            lambda p: mlx_target(p, DENSE, changes={"num_hidden_layers": 48}),
        )
        with self.assertRaisesRegex(models.ModelError, "no supported model"):
            self.prepare(selection(self.root, "someone/renamed-27b"))
        self.assertEqual(fake.requests, [("someone/renamed-27b", None)])
        self.assertEqual(fake.downloads, ["someone/renamed-27b/config.json"])

    def test_only_a_richengine_manifest_makes_a_legacy_package(self):
        def target(root):
            mlx_target(root, DENSE)
            (root / "manifest.json").write_text(json.dumps({"name": "a tool's file"}))

        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "b" * 40, target)
        package = {"format": {"name": "richengine-packed-q4"}}
        fake.publish(
            "someone/package",
            "c" * 40,
            lambda p: (
                p.mkdir(parents=True),
                (p / "manifest.json").write_text(json.dumps(package)),
            ),
        )
        packaged = selection(self.root, "someone/package", language_only=False)
        with mock.patch.object(legacy, "prepare") as install_package:
            self.prepare(selection(self.root))
            self.prepare(packaged)
        install_package.assert_called_once_with(packaged)
        self.assertEqual(
            assembly.verify(selection(self.root).link)["sources"]["target"]["revision"],
            "b" * 40,
        )

    def test_a_package_rejects_source_options(self):
        fake = FakeHub(self, self.cache)
        fake.publish(
            "someone/package",
            "c" * 40,
            lambda p: (
                p.mkdir(parents=True),
                (p / "manifest.json").write_text(
                    json.dumps({"format": {"name": "richengine-packed-q4"}})
                ),
            ),
        )
        for options in ({"revision": "c" * 40}, {"language_only": True}):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(models.ModelError, "require an upstream"),
            ):
                self.prepare(
                    selection(
                        self.root,
                        "someone/package",
                        **{"language_only": False} | options,
                    )
                )
        self.assertEqual(fake.downloads, ["someone/package/manifest.json"])

    def test_only_mlx_affine_quantization_is_accepted(self):
        def target(quantization):
            def build(root):
                mlx_target(root, DENSE)
                config = json.loads((root / "config.json").read_text())
                del config["quantization"]
                (root / "config.json").write_text(json.dumps(config | quantization))

            return build

        fake = fake_hub(self, self.cache)
        for name, quantization in (
            # A transformers quantization_config alone is another method.
            (
                "gptq",
                {
                    "quantization_config": {
                        "quant_method": "gptq",
                        "bits": 4,
                        "group_size": 64,
                    }
                },
            ),
            (
                "awq",
                {
                    "quantization_config": {
                        "quant_method": "awq",
                        "bits": 4,
                        "group_size": 64,
                    }
                },
            ),
            ("mxfp4", {"quantization": {"mode": "mxfp4", "bits": 4, "group_size": 64}}),
            # Outside the oQ affine matrix (2, 3, 4, 5, 6 or 8 bits,
            # groups of 64 or 128).
            ("q7", {"quantization": {"bits": 7, "group_size": 64}}),
            ("g32", {"quantization": {"bits": 4, "group_size": 32}}),
            ("g256", {"quantization": {"bits": 4, "group_size": 256}}),
        ):
            with self.subTest(name=name):
                fake.publish(f"someone/{name}", "b" * 40, target(quantization))
                with self.assertRaisesRegex(
                    models.ModelError, "requires an MLX affine checkpoint"
                ):
                    self.prepare(selection(self.root, f"someone/{name}"))
        # A per-module override outside the matrix refuses early, naming
        # the module.
        fake.publish(
            "someone/q2-embed",
            "d" * 40,
            target(
                {
                    "quantization": {
                        "bits": 4,
                        "group_size": 64,
                        "mode": "affine",
                        "model.embed_tokens": {"bits": 2, "group_size": 32},
                    }
                }
            ),
        )
        with self.assertRaisesRegex(
            models.ModelError, "model.embed_tokens at 2 bits/group-32"
        ):
            self.prepare(selection(self.root, "someone/q2-embed"))
        # Everything in the matrix installs: uniform 8-bit, the oQ
        # per-module overrides (the LFM2.5 exports' 6-bit model.embed_tokens
        # among them) and a group-128 global.
        for name, quantization in (
            ("q8", {"bits": 8, "group_size": 64, "mode": "affine"}),
            ("q8g128", {"bits": 8, "group_size": 128}),
            (
                "oq4e",
                {
                    "bits": 4,
                    "group_size": 64,
                    "mode": "affine",
                    "model.embed_tokens": {"bits": 8, "group_size": 64},
                    "model.layers.0.self_attn.v_proj": {
                        "bits": 6,
                        "group_size": 128,
                    },
                },
            ),
            (
                "q4-override",
                {
                    "bits": 4,
                    "group_size": 64,
                    "mode": "affine",
                    "model.lm_head": {"bits": 4, "group_size": 64},
                },
            ),
        ):
            with self.subTest(name=name):
                fake.publish(
                    f"someone/{name}", "f" * 40, target({"quantization": quantization})
                )
                self.prepare(selection(self.root, f"someone/{name}"))
                assembly.verify(selection(self.root, f"someone/{name}").link)
        # MLX writes both keys, and states the mode only in newer versions.
        affine = {"bits": 4, "group_size": 64, "mode": "affine"}
        fake.publish(
            "someone/mlx",
            "c" * 40,
            target({"quantization": affine, "quantization_config": affine}),
        )
        self.prepare(selection(self.root, "someone/mlx"))
        assembly.verify(selection(self.root, "someone/mlx").link)

    def test_missing_metadata_never_falls_back_to_another_repository(self):
        required = (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "preprocessor_config.json",
        )
        fake = FakeHub(self, self.cache)
        for missing in required:
            with self.subTest(missing=missing):
                fake.publish(
                    "user/custom",
                    "a" * 40,
                    lambda p: (
                        p.mkdir(parents=True, exist_ok=True),
                        [
                            (p / name).write_text("{}")
                            for name in ("model.safetensors", *required)
                            if name != missing
                        ],
                    ),
                )
                chosen = selection(self.root, "user/custom", language_only=False)
                with self.assertRaisesRegex(
                    models.ModelError, "must come from the target repository"
                ) as refused:
                    self.prepare(chosen)
                # A text-only checkpoint lacks only the processor.
                self.assertEqual(
                    "use --language-only to serve text only" in str(refused.exception),
                    missing == "preprocessor_config.json",
                )
                self.assertEqual(fake.downloads, [])
                self.assertFalse(chosen.models_root.exists())
                shutil.rmtree(fake.remote)

    def test_source_assembly_pairs_the_draft_by_architecture(self):
        fake = FakeHub(self, self.cache)
        fake.publish(
            "someone/my-favourite-model", "a" * 40, lambda p: mlx_target(p, MOE)
        )
        fake.publish(MOE.draft.repo, DRAFT_COMMIT, lambda p: draft_dir(p, MOE))
        # The name says nothing about the model; the configuration does.
        chosen = selection(self.root, "someone/my-favourite-model")
        self.prepare(chosen)
        self.assertEqual(
            fake.requests,
            [
                ("someone/my-favourite-model", None),
                (MOE.draft.repo, None),
            ],
        )
        record = assembly.verify(chosen.link)
        self.assertEqual(record["family"], MOE.name)
        self.assertEqual(
            record["sources"],
            {
                "target": {"repo": chosen.model, "revision": "a" * 40},
                "draft": {"repo": MOE.draft.repo, "revision": DRAFT_COMMIT},
            },
        )
        self.assertEqual(record["vision_format"], "none")
        self.assertFalse((chosen.link / "manifest.json").exists())
        self.assertFalse((chosen.link / "vision").exists())
        snapshot = fake.snapshot(chosen.model, "a" * 40)
        for name in ("tokenizer.json", "tokenizer_config.json"):
            link = (chosen.link / "tokenizer" / name).readlink()
            self.assertEqual(link.parent.name, ".blobs")
            self.assertEqual(link.read_bytes(), (snapshot / name).read_bytes())
        # The paths the native loaders and the tokenizer read (assembly.py).
        for name in ("config.json", "target/config.json", "tokenizer/config.json"):
            link = (chosen.link / name).readlink()
            self.assertEqual(link.parent.name, ".blobs")
            self.assertEqual(link.read_bytes(), (snapshot / "config.json").read_bytes())
        self.assertEqual(
            (chosen.link / "draft/model.safetensors").read_bytes(), b"draft"
        )
        (snapshot / "tokenizer.json").write_text("changed size")
        with self.assertRaises(models.ModelError):
            assembly.verify(chosen.link)

    def test_owned_blobs_hardlink_survive_sources_and_gc_prunes_orphans(self):
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        link = chosen.link / "target/config.json"
        blob = link.readlink()
        source = (
            self.cache / hub.folder_name(MODEL) / "snapshots" / ("a" * 40) / "config.json"
        )
        self.assertEqual(
            blob.parent.resolve(), (self.root / "models/.blobs").resolve()
        )
        self.assertEqual(
            (blob.stat().st_dev, blob.stat().st_ino),
            (source.stat().st_dev, source.stat().st_ino),
        )
        source.unlink()
        self.assertEqual(assembly.verify(chosen.link)["model"], MODEL)
        orphan = blob.parent / "orphan"
        orphan.write_bytes(b"orphan")
        orphans = hub_gc.owned_blob_plan(self.root / "models")
        self.assertIn(orphan.resolve(), [path.resolve() for path in orphans])
        self.assertNotIn(blob.resolve(), [path.resolve() for path in orphans])
        with models.installation_lock(self.root / "models"):
            assembly.collect_garbage(self.root / "models")
        self.assertTrue(blob.exists())
        self.assertFalse(orphan.exists())

    def test_packed_cache_gc_keeps_live_assembly_entries(self):
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        live_name = chosen.link.resolve().name
        cache_root = self.root / "packed-cache"
        live = cache_root / "live"
        orphan = cache_root / "orphan"
        for entry in (live, orphan):
            (entry / ".owners").mkdir(parents=True)
            (entry / "layer-0.bin").write_bytes(b"weights")
        (live / ".owners" / live_name).write_text(str(chosen.link.resolve()))
        (orphan / ".owners" / ("d" * 64)).write_text("retired")
        plan = hub_gc.packed_cache_plan(chosen.models_root, cache_root)
        self.assertNotIn(live, plan)
        self.assertIn(orphan, plan)
        freed = hub_gc.execute(
            {
                "info": None,
                "owned_blobs": {},
                "packed_cache": plan,
                "dead_revisions": [],
                "incomplete": [],
                "shared_blobs": {},
                "cache_dir": self.cache,
            }
        )
        self.assertEqual(freed, plan[orphan])
        self.assertTrue(live.is_dir())
        self.assertFalse(orphan.exists())

    def test_thin_mlx_install_drops_sources_after_cache_validation(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root, thin=True)
        output, _ = self.prepare(chosen)
        self.assertIn("Installing", output)
        self.assertIn("thin: payload links stay until the first successful serve", output)
        self.assertIn("Linking weights into the model store", output)
        record = assembly.verify(chosen.link)
        self.assertIs(record["thin"], True)
        self.assertTrue((chosen.link / "target/packed-manifest.json").is_file())
        self.assertTrue((chosen.link / "target/packed-sources").is_file())
        self.assertEqual(
            {entry["ctime_ns"] for entry in record["files"].values()}, {0}
        )
        digest = chosen.link.resolve().name
        payload = chosen.link / "target/model.safetensors"
        blob = payload.readlink()
        self.assertEqual(blob.parent.name, ".blobs")

        # Missing payload is corruption until the runtime has validated a
        # complete packed cache for this exact assembly.
        payload.unlink()
        cache_root = self.root / "packed-cache"
        with (
            mock.patch.dict(
                os.environ, {"RICHENGINE_PACKED_CACHE_ROOT": str(cache_root)}
            ),
            mock.patch.object(
                assembly, "_engine_fingerprint_text", return_value="fingerprint"
            ),
        ):
            with self.assertRaisesRegex(models.ModelError, "file missing"):
                assembly.verify(chosen.link)
        os.symlink(blob, payload)

        entry = cache_root / "cache-key"
        (entry / ".validated").mkdir(parents=True)
        (entry / "layer-0.bin").write_bytes(b"weights")
        (entry / ".packed").write_text("layer-0.bin 0 0 0 7\n")
        (entry / ".validated" / chosen.link.resolve().name).write_text("assembly\nfingerprint\n")
        target_ref = hub.pinned(fake.snapshot(MODEL, "a" * 40), chosen.link)
        self.assertTrue(target_ref.is_file())
        with (
            mock.patch.dict(
                os.environ, {"RICHENGINE_PACKED_CACHE_ROOT": str(cache_root)}
            ),
            mock.patch.object(
                assembly, "_engine_fingerprint_text", return_value="fingerprint"
            ),
        ):
            with contextlib.redirect_stdout(io.StringIO()) as notice:
                self.assertIsNone(upstream._retain_installed(chosen))
            self.assertIn("thin: dropped 1 payload links", notice.getvalue())
            self.assertIn(str(cache_root), notice.getvalue())
            record = assembly.verify(chosen.link)
            self.assertTrue(assembly.thin_cache_valid(chosen.link))
        with mock.patch.object(
            assembly, "_engine_fingerprint_text", return_value="rebuilt"
        ):
            self.assertFalse(assembly.thin_cache_valid(chosen.link))
        self.assertFalse(payload.exists())
        self.assertFalse(blob.exists())
        self.assertFalse(target_ref.exists())
        self.assertIs(record["thin"], True)

        # Losing the packed cache makes verification fail again; the next
        # prepare redownloads/rebuilds the source-backed assembly, after
        # which the runtime can pack and validate a new cache. The rebuilt
        # record is byte-identical — the relinked blobs' volatile ctime is
        # not in it — so the assembly keeps its digest and the runtime's
        # owner and validation markers still name it.
        shutil.rmtree(cache_root)
        with mock.patch.dict(
            os.environ, {"RICHENGINE_PACKED_CACHE_ROOT": str(cache_root)}
        ):
            self.prepare(chosen)
            assembly.verify(chosen.link)
        self.assertTrue(payload.is_file())
        self.assertEqual(chosen.link.resolve().name, digest)

    def test_abandon_thin_sources_strips_records_and_recovers_by_download(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root, thin=True)
        self.prepare(chosen)
        old = chosen.link.resolve()
        payload = chosen.link / "target/model.safetensors"
        blob = payload.readlink()
        target_ref = hub.pinned(fake.snapshot(MODEL, "a" * 40), chosen.link)
        self.assertTrue(target_ref.is_file())
        # The live thin state this operation serves: the post-validation drop
        # has already removed the payload symlink; only its record and blob
        # remain as repair metadata.
        payload.unlink()

        cache_root = self.root / "packed-cache"
        entry = cache_root / "cache-key"
        (entry / ".validated").mkdir(parents=True)
        (entry / "layer-0.bin").write_bytes(b"weights")
        (entry / ".packed").write_text("layer-0.bin 0 0 0 7\n")
        (entry / ".validated" / old.name).write_text("assembly\nfingerprint\n")
        patches = (
            mock.patch.dict(
                os.environ, {"RICHENGINE_PACKED_CACHE_ROOT": str(cache_root)}
            ),
            mock.patch.object(
                assembly, "_engine_fingerprint_text", return_value="fingerprint"
            ),
        )
        with patches[0], patches[1]:
            with models.installation_lock(chosen.models_root):
                result = assembly.abandon_thin_sources(chosen.link, chosen.models_root)
            new = result["assembly"]
            self.assertFalse(result["already"])
            self.assertNotEqual(new.name, old.name)
            self.assertEqual(chosen.link.resolve(), new)
            self.assertFalse(old.exists())
            self.assertFalse((new / "target/model.safetensors").exists())
            self.assertFalse(blob.exists())
            self.assertFalse(target_ref.exists())
            self.assertTrue((entry / ".validated" / new.name).is_file())
            self.assertTrue((entry / ".owners" / new.name).is_file())
            record = assembly.verify(chosen.link)
            abandoned = record["files"]["target/model.safetensors"]
            self.assertEqual(
                set(abandoned), {"bytes", "digest", "source_abandoned"}
            )
            self.assertIs(abandoned["source_abandoned"], True)
            pinned_repos = {repo for _path, repo in assembly.pins(record, new)}
            self.assertNotIn(MODEL, pinned_repos)
            self.assertIn(DENSE.draft.repo, pinned_repos)

            # Without the validated cache the abandoned install is not
            # self-sufficient: verification fails so prepare rebuilds it.
            shutil.rmtree(cache_root)
            with self.assertRaisesRegex(models.ModelError, "thin packed cache"):
                assembly.verify(chosen.link)

        # Once gc has removed the target snapshot too, recovery has no local
        # payload entries to resolve: the recorded upstream revision is listed
        # and its payload is downloaded again.
        shutil.rmtree(self.cache / hub.folder_name(MODEL))
        fake.downloads.clear()
        self.prepare(chosen)
        self.assertIn(f"{MODEL}/model.safetensors", fake.downloads)
        self.assertTrue((chosen.link / "target/model.safetensors").is_file())
        record = assembly.verify(chosen.link)
        self.assertIn("path", record["files"]["target/model.safetensors"])

    def test_gc_preserves_only_pins_a_live_installation_needs(self):
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        needed_commit = "a" * 40
        stale_commit = "c" * 40
        folder = self.cache / hub.folder_name(MODEL)
        # Even a pin written by a retired selection protects the snapshot a
        # live installation still records as its repair source. Conversely, a
        # live owner's pin of a revision no installation needs protects nothing.
        needed_ref = folder / "refs/richengine" / ("e" * 64) / needed_commit
        stale_ref = (
            folder
            / "refs/richengine"
            / hub.pin_owner(chosen.link)
            / stale_commit
        )
        for ref in (needed_ref, stale_ref):
            ref.parent.mkdir(parents=True, exist_ok=True)
            ref.write_text(ref.name)
        needed_file = folder / "snapshots" / needed_commit / "config.json"
        stale_file = folder / "snapshots" / stale_commit / "config.json"
        revision_files = {
            needed_commit: [SimpleNamespace(file_path=needed_file)],
            stale_commit: [SimpleNamespace(file_path=stale_file)],
        }
        info = SimpleNamespace(
            repos=[
                SimpleNamespace(
                    repo_id=MODEL,
                    repo_path=folder,
                    size_on_disk=0,
                    revisions=[
                        SimpleNamespace(
                            commit_hash=commit,
                            files=files,
                            size_on_disk=0,
                        )
                        for commit, files in revision_files.items()
                    ],
                )
            ],
            incomplete_files=[],
        )
        strategy = SimpleNamespace(expected_freed_size=123, execute=mock.Mock())
        delete_revisions = mock.Mock(return_value=strategy)
        info.delete_revisions = delete_revisions
        with mock.patch("huggingface_hub.scan_cache_dir", return_value=info):
            result = hub_gc.plan(chosen.models_root, self.cache)
        self.assertIn(stale_commit, result["dead_revisions"])
        self.assertNotIn(needed_commit, result["dead_revisions"])
        freed = hub_gc.execute_detailed(result)
        delete_revisions.assert_called_once_with(stale_commit)
        strategy.execute.assert_called_once_with()
        self.assertEqual(freed["revisions"], 123)

    def test_thin_drop_keeps_blobs_shared_with_vision_entries(self):
        # Qwen3.8-27B's layout: one repository shard holds both language and
        # vision_tower tensors, so target/ and vision/ link the same file.
        # Dropping the thin target payloads must not unlink the blob the
        # vision entry of the same record still references.
        shards = {
            "vision_tower.blocks.0.attn.qkv.weight": "model-00001-of-00002.safetensors",
            "language_model.model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "language_model.lm_head.weight": "model-00002-of-00002.safetensors",
        }

        def target(root):
            mlx_target(root, DENSE)
            (root / "model.safetensors").unlink()
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": shards})
            )
            header = b"{}"
            for name in set(shards.values()):
                # Distinct data bytes per shard: the two files are different
                # blobs, as the real checkpoint's are.
                (root / name).write_bytes(
                    struct.pack("<Q", len(header)) + header + name.encode()
                )
            (root / "preprocessor_config.json").write_text(json.dumps(PROCESSOR))

        fake = FakeHub(self, self.cache)
        fake.publish(MODEL, "a" * 40, target)
        fake.publish(DENSE.draft.repo, DRAFT_COMMIT, lambda path: draft_dir(path, DENSE))
        chosen = selection(self.root, thin=True, language_only=False)
        self.prepare(chosen)
        record = assembly.verify(chosen.link)
        self.assertIs(record["thin"], True)
        shared = record["files"]["vision/model-00001-of-00002.safetensors"]["path"]
        self.assertEqual(
            record["files"]["target/model-00001-of-00002.safetensors"]["path"], shared
        )
        blob = Path(shared)
        self.assertEqual(blob.parent.name, ".blobs")

        cache_root = self.root / "packed-cache"
        entry = cache_root / "cache-key"
        (entry / ".validated").mkdir(parents=True)
        (entry / "layer-0.bin").write_bytes(b"weights")
        (entry / ".packed").write_text("layer-0.bin 0 0 0 7\n")
        (entry / ".validated" / chosen.link.resolve().name).write_text(
            "assembly\nfingerprint\n"
        )
        with (
            mock.patch.dict(
                os.environ, {"RICHENGINE_PACKED_CACHE_ROOT": str(cache_root)}
            ),
            mock.patch.object(
                assembly, "_engine_fingerprint_text", return_value="fingerprint"
            ),
        ):
            self.assertIsNone(upstream._retain_installed(chosen))
        # Both target payloads are dropped; the shared blob stays for vision,
        # the shard only the target used is gone, and the record verifies.
        self.assertFalse((chosen.link / "target/model-00001-of-00002.safetensors").exists())
        self.assertFalse((chosen.link / "target/model-00002-of-00002.safetensors").exists())
        self.assertTrue((chosen.link / "vision/model-00001-of-00002.safetensors").is_file())
        self.assertTrue(blob.exists())
        target_only = Path(
            record["files"]["target/model-00002-of-00002.safetensors"]["path"]
        )
        self.assertFalse(target_only.exists())
        with mock.patch.object(
            assembly, "_engine_fingerprint_text", return_value="fingerprint"
        ):
            with mock.patch.dict(
                os.environ, {"RICHENGINE_PACKED_CACHE_ROOT": str(cache_root)}
            ):
                assembly.verify(chosen.link)

    def test_thin_installs_mixed_quantization_sources(self):
        # Per-module oQ overrides thin as a uniform affine target does: the
        # manifest the install writes preserves the tensor index the runtime
        # replans the per-module specs from after the payload is dropped.
        fake = FakeHub(self, self.cache)
        def oq_target(path):
            mlx_target(path, DENSE)
            config = json.loads((path / "config.json").read_text())
            config["quantization"] = {
                "bits": 4,
                "group_size": 64,
                "model.embed_tokens": {"bits": 8, "group_size": 64},
            }
            (path / "config.json").write_text(json.dumps(config))

        fake.publish("someone/oq", "e" * 40, oq_target)
        fake.publish(DENSE.draft.repo, DRAFT_COMMIT, lambda path: draft_dir(path, DENSE))
        chosen = selection(self.root, "someone/oq", thin=True)
        output, _ = self.prepare(chosen)
        self.assertIn("thin: payload links stay until the first successful serve", output)
        record = assembly.verify(chosen.link)
        self.assertIs(record["thin"], True)
        self.assertEqual(record["target_format"], "mlx-affine")
        self.assertTrue((chosen.link / "target/packed-manifest.json").is_file())
        self.assertTrue((chosen.link / "target/packed-sources").is_file())

    def test_mlx_vision_links_only_the_shards_holding_the_tower(self):
        shards = {
            "vision_tower.blocks.0.attn.qkv.weight": "model-00001-of-00002.safetensors",
            "language_model.model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "language_model.lm_head.weight": "model-00002-of-00002.safetensors",
        }

        def target(root):
            mlx_target(root, DENSE)
            (root / "model.safetensors").unlink()
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": shards})
            )
            for name in set(shards.values()):
                (root / name).write_text(name)
            (root / "preprocessor_config.json").write_text(json.dumps(PROCESSOR))

        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "a" * 40, target)
        chosen = selection(self.root, language_only=False)
        self.prepare(chosen)
        self.assertEqual(assembly.verify(chosen.link)["vision_format"], "safetensors")
        self.assertFalse((chosen.link / "processor").exists())
        self.assertEqual(
            sorted(p.name for p in (chosen.link / "vision").iterdir()),
            ["config.json", "model-00001-of-00002.safetensors"],
        )
        self.assertEqual(
            sorted(p.name for p in (chosen.link / "target").iterdir()),
            ["config.json", *sorted(set(shards.values()))],
        )
        # A checkpoint without the tower cannot serve images.
        del shards["vision_tower.blocks.0.attn.qkv.weight"]
        fake.publish("someone/text-model", "b" * 40, target)
        with self.assertRaisesRegex(models.ModelError, "no vision tower"):
            self.prepare(
                selection(self.root, "someone/text-model", language_only=False)
            )

    def test_a_shard_name_read_as_a_glob_is_never_downloaded(self):
        def target(root):
            mlx_target(root, DENSE)
            (root / "model.safetensors").unlink()
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"lm_head.weight": "model-*.safetensors"}})
            )
            (root / "model-*.safetensors").write_text("{}")

        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "a" * 40, target)
        with self.assertRaisesRegex(models.ModelError, "unsupported file name"):
            self.prepare(selection(self.root))
        self.assertNotIn(f"{MODEL}/model-*.safetensors", fake.downloads)

    def test_a_single_checkpoint_file_is_searched_for_the_tower_by_header(self):
        def checkpoint(tensors):
            def build(root):
                mlx_target(root, DENSE)
                header = json.dumps(
                    {
                        t: {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}
                        for t in tensors
                    }
                    | {"__metadata__": {"format": "mlx"}}
                ).encode()
                (root / "model.safetensors").write_bytes(
                    len(header).to_bytes(8, "little") + header + b"\0"
                )
                (root / "preprocessor_config.json").write_text(json.dumps(PROCESSOR))

            return build

        fake = fake_hub(self, self.cache)
        fake.publish(
            MODEL,
            "b" * 40,
            checkpoint(
                ["vision_tower.patch_embed.weight", "language_model.lm_head.weight"]
            ),
        )
        chosen = selection(self.root, language_only=False)
        self.prepare(chosen)
        self.assertEqual(
            sorted(p.name for p in (chosen.link / "vision").iterdir()),
            ["config.json", "model.safetensors"],
        )
        fake.publish(
            "someone/text", "c" * 40, checkpoint(["language_model.lm_head.weight"])
        )
        with self.assertRaisesRegex(models.ModelError, "no vision tower"):
            self.prepare(selection(self.root, "someone/text", language_only=False))
        # Its header was read by range requests, not a download.
        self.assertNotIn("someone/text/model.safetensors", fake.downloads)
        self.assertIn("someone/text/model.safetensors", fake.range_reads)

    def test_a_cached_file_is_read_from_the_cache(self):
        fake = FakeHub(self, self.cache)
        fake.publish(MODEL, "a" * 40, lambda p: mlx_target(p, DENSE))
        repo = hub.Repository.resolve(MODEL)
        repo.download({"config.json"})
        with repo.open("config.json") as stream:
            self.assertEqual(json.load(stream)["quantization"]["bits"], 4)
        with repo.open("tokenizer.json") as stream:
            self.assertEqual(stream.read(), b"{}")
        self.assertEqual(fake.range_reads, [f"{MODEL}/tokenizer.json"])

    def test_unchanged_commits_start_with_a_request_each_and_no_download(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        fake.requests.clear(), fake.downloads.clear()
        output, _ = self.prepare(chosen)
        self.assertEqual(fake.requests, [(MODEL, None), (DENSE.draft.repo, None)])
        self.assertEqual(fake.downloads, [])
        self.assertIn("is already installed", output)

    def test_moved_commit_is_installed_and_published_atomically(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        output, _ = self.prepare(chosen)
        self.assertIn("Fetching 4 file(s), 0.00 GB, from " + MODEL, output)
        old = chosen.link.resolve()
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        fake.requests.clear(), fake.downloads.clear()
        rename = assembly.os.rename

        def publish(stage, destination):
            # The old assembly stays in use until the new one is complete.
            self.assertEqual(chosen.link.resolve(), old)
            rename(stage, destination)

        with mock.patch.object(assembly.os, "rename", side_effect=publish):
            output, _ = self.prepare(chosen)
        self.assertIn(f"{MODEL} moved from {'a' * 12} to {'b' * 12}.", output)
        self.assertEqual(
            assembly.verify(chosen.link)["sources"]["target"]["revision"], "b" * 40
        )
        self.assertEqual(fake.requests, [(MODEL, None), (DENSE.draft.repo, None)])
        self.assertNotIn(f"{DENSE.draft.repo}/model.safetensors", fake.downloads)
        self.assertEqual(pins(self.cache), sorted(["b" * 40, DRAFT_COMMIT]))

    def test_publishing_removes_what_no_installation_uses(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        first = chosen.link.resolve()
        # A server holds the assembly it serves.
        _, server = assembly.hold(chosen.link, chosen.models_root)
        self.addCleanup(server.close)
        # Staging an interrupted installation left behind.
        stale = [
            chosen.models_root / ".resolved/.loading-x",
            chosen.models_root / ".metadata/.loading-y",
            chosen.models_root / "mlx-community/.prepare-Qwen3.8-27B-4bit-z",
            chosen.models_root / ".selections/.prepare-w",
        ]
        for path in stale:
            path.mkdir(parents=True)
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        self.prepare(chosen)
        second = chosen.link.resolve()
        self.assertEqual(
            sorted(p.name for p in (chosen.models_root / ".resolved").iterdir()),
            sorted([first.name, second.name]),
        )
        self.assertFalse(any(path.exists() for path in stale))
        # Released by its server and linked by no selection, it goes next.
        server.close()
        fake.publish(MODEL, "c" * 40, lambda p: mlx_target(p, DENSE))
        self.prepare(chosen)
        self.assertEqual(
            [p.name for p in (chosen.models_root / ".resolved").iterdir()],
            [chosen.link.resolve().name],
        )
        assembly.verify(chosen.link)

    def test_unreachable_hub_starts_the_installed_assembly(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        for failure in (
            httpx.ConnectError("[Errno 8] nodename nor servname provided"),
            httpx.ConnectTimeout(""),
            http_error(500),
            http_error(401),
            http_error(403),
            http_error(404),
        ):
            with self.subTest(failure=failure):
                fake.failure = failure
                fake.requests.clear()
                output, _ = self.prepare(chosen)
                reason = hub.reason(failure)
                self.assertNotIn("\n", reason)
                self.assertIn(
                    f"Could not reach the Hub ({reason}); "
                    f"using the installed {MODEL}@{'a' * 12}.\n",
                    output,
                )
                self.assertIn("is already installed", output)
                # A Hub that did not answer for the target is not asked for the
                # draft.
                self.assertEqual(fake.requests, [(MODEL, None)])

    def test_unreachable_hub_without_an_installation_is_the_error(self):
        fake = fake_hub(self, self.cache)
        fake.failure = http_error(404)
        with self.assertRaisesRegex(
            models.ModelError,
            "cannot resolve someone/other: 404 Client Error.*; neither this "
            "installation nor the Hub cache records a commit for the default branch",
        ):
            self.prepare(selection(self.root, "someone/other"))

    def test_commit_and_offline_selections_make_no_request(self):
        fake = fake_hub(self, self.cache)
        pinned = selection(self.root, revision="a" * 40)
        self.prepare(pinned)
        self.prepare(selection(self.root))
        fake.requests.clear(), fake.downloads.clear()
        output, _ = self.prepare(pinned)
        self.assertIn("is already installed", output)
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            output, _ = self.prepare(selection(self.root))
        self.assertIn("is already installed", output)
        self.assertEqual((fake.requests, fake.downloads), ([], []))

    def test_new_commit_rejected_before_download_keeps_the_installed_one(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        installed = chosen.link.resolve()
        fake.publish(
            MODEL, "b" * 40, lambda p: mlx_target(p, DENSE, changes={"head_dim": 128})
        )
        _, warnings = self.prepare(chosen)
        self.assertIn(
            f"Warning: keeping the installed {MODEL}@{'a' * 12}; cannot install "
            f"{MODEL}@{'b' * 40}: no supported model has this architecture",
            warnings,
        )
        self.assertEqual(chosen.link.resolve(), installed)

    def test_new_commit_whose_download_fails_keeps_the_installed_one(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        installed = chosen.link.resolve()
        fake.publish(MODEL, "c" * 40, lambda p: mlx_target(p, DENSE))
        fake.download_failure = httpx.ReadTimeout("timed out")
        _, warnings = self.prepare(chosen)
        self.assertIn(
            f"cannot install {MODEL}@{'c' * 40}: cannot install {MODEL}: timed out",
            warnings,
        )
        self.assertEqual(chosen.link.resolve(), installed)
        self.assertEqual(pins(self.cache), sorted(["a" * 40, DRAFT_COMMIT]))
        # Nothing installed: the rejection is the error.
        with self.assertRaisesRegex(models.ModelError, "timed out"):
            self.prepare(selection(self.root, revision="c" * 40))

    def test_a_moved_draft_reassembles_the_installed_target(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        fake.publish(DENSE.draft.repo, "e" * 40, lambda p: draft_dir(p, DENSE))
        fake.requests.clear(), fake.downloads.clear()
        output, _ = self.prepare(chosen)
        self.assertIn(
            f"{DENSE.draft.repo} moved from {DRAFT_COMMIT[:12]} to {'e' * 12}", output
        )
        self.assertEqual(
            assembly.verify(chosen.link)["sources"],
            {
                "target": {"repo": MODEL, "revision": "a" * 40},
                "draft": {"repo": DENSE.draft.repo, "revision": "e" * 40},
            },
        )
        # Only the new draft is fetched; the target is not downloaded again.
        self.assertEqual(fake.requests, [(MODEL, None), (DENSE.draft.repo, None)])
        self.assertTrue(
            all(name.startswith(DENSE.draft.repo + "/") for name in fake.downloads)
        )
        self.assertEqual(pins(self.cache), sorted(["a" * 40, "e" * 40]))

    def test_an_installation_of_another_draft_repository_moves_to_the_familys(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        other = dataclasses.replace(
            DENSE, draft=dataclasses.replace(DENSE.draft, repo="someone/other-draft")
        )
        fake.publish(other.draft.repo, "c" * 40, lambda p: draft_dir(p, DENSE))
        with mock.patch.object(families, "FAMILIES", (other, MOE)):
            self.prepare(chosen)
        fake.requests.clear()
        output, _ = self.prepare(chosen)
        self.assertIn(
            f"its draft is now {DENSE.draft.repo}@{DRAFT_COMMIT[:12]}", output
        )
        self.assertEqual(
            assembly.verify(chosen.link)["sources"]["draft"],
            {"repo": DENSE.draft.repo, "revision": DRAFT_COMMIT},
        )
        self.assertEqual(fake.requests, [(MODEL, None), (DENSE.draft.repo, None)])
        # Its pin of the repository it no longer links is retired too.
        self.assertEqual(pins(self.cache), sorted(["a" * 40, DRAFT_COMMIT]))

    def test_a_draft_the_hub_cannot_resolve_keeps_the_installed_one(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        # The draft's main names a commit the Hub cannot serve.
        fake.branches[DENSE.draft.repo, "main"] = "f" * 40
        fake.downloads.clear()
        output, _ = self.prepare(chosen)
        self.assertIn("Could not reach the Hub (404 Client Error", output)
        self.assertIn(
            f"using the installed draft {DENSE.draft.repo}@{DRAFT_COMMIT[:12]}.", output
        )
        self.assertIn("is already installed", output)
        self.assertEqual(
            assembly.verify(chosen.link)["sources"]["draft"]["revision"],
            DRAFT_COMMIT,
        )
        self.assertEqual(fake.downloads, [])

    def move_target_and_draft(self, build_draft, failing_revision=None):
        """Install MODEL, then start with MODEL moved to b*40 and DENSE's draft
        repository moved to e*40, built by build_draft; fetches of
        failing_revision fail. The warnings of that start."""
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE))
        fake.publish(DENSE.draft.repo, "e" * 40, build_draft)
        fetch = fake.fetch

        def fetch_or_fail(repo_id, name, revision):
            if revision == failing_revision:
                raise OSError(errno.ECONNRESET, "connection reset by peer")
            return fetch(repo_id, name, revision)

        with mock.patch.object(fake, "fetch", side_effect=fetch_or_fail):
            _, warnings = self.prepare(chosen)
        # The new target is installed with the installed draft.
        self.assertEqual(
            assembly.verify(chosen.link)["sources"],
            {
                "target": {"repo": MODEL, "revision": "b" * 40},
                "draft": {"repo": DENSE.draft.repo, "revision": DRAFT_COMMIT},
            },
        )
        self.assertEqual(pins(self.cache), sorted(["b" * 40, DRAFT_COMMIT]))
        return warnings

    def test_a_new_draft_whose_download_fails_keeps_the_installed_draft(self):
        warnings = self.move_target_and_draft(
            lambda p: draft_dir(p, DENSE), failing_revision="e" * 40
        )
        self.assertIn(
            f"Warning: cannot use the {DENSE.name} draft {DENSE.draft.repo}@"
            f"{'e' * 12}; keeping the installed one: cannot fetch the {DENSE.name} "
            f"draft: [Errno {errno.ECONNRESET}] connection reset by peer",
            warnings,
        )

    def test_a_new_draft_without_weights_keeps_the_installed_draft(self):
        def incomplete(root):
            draft_dir(root, DENSE)
            (root / "model.safetensors").unlink()

        warnings = self.move_target_and_draft(incomplete)
        self.assertIn(
            f"Warning: cannot use the {DENSE.name} draft {DENSE.draft.repo}@"
            f"{'e' * 12}; keeping the installed one: {DENSE.draft.repo} does not "
            f"contain a DFlash2 checkpoint for {DENSE.name}",
            warnings,
        )

    def test_a_new_draft_of_another_architecture_keeps_the_installed_draft(self):
        warnings = self.move_target_and_draft(
            lambda p: draft_dir(p, DENSE, **{"dflash_config.block_size": 16})
        )
        self.assertIn(
            f"Warning: cannot use the {DENSE.name} draft {DENSE.draft.repo}@"
            f"{'e' * 12}; keeping the installed one: draft configuration is "
            f"incompatible with {DENSE.name}: dflash_config.block_size 16, not 8",
            warnings,
        )

    def test_a_moved_hub_cache_starts_the_installation_it_links(self):
        # HF_HUB_CACHE may name another folder than the one an installation
        # was built from; its links still name its files there.
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        pinned = selection(self.root, revision="a" * 40)
        self.prepare(chosen)
        self.prepare(pinned)
        installed = pins(self.cache)
        moved = self.root / "moved"
        moved.mkdir()
        fake.requests.clear(), fake.downloads.clear()
        for name, start, requests in (
            (
                "the Hub answers",
                lambda: self.prepare(chosen),
                [(MODEL, None), (DENSE.draft.repo, None)],
            ),
            ("a commit revision", lambda: self.prepare(pinned), []),
            ("offline", lambda: self.prepare(chosen), []),
        ):
            with (
                self.subTest(start=name),
                mock.patch("huggingface_hub.constants.HF_HUB_CACHE", str(moved)),
                mock.patch(
                    "huggingface_hub.constants.HF_HUB_OFFLINE", name == "offline"
                ),
            ):
                output, _ = start()
                self.assertIn("is already installed", output)
                self.assertEqual(fake.requests, requests)
                self.assertEqual(fake.downloads, [])
                fake.requests.clear()
        self.assertEqual(pins(self.cache), installed)
        self.assertEqual(list(moved.iterdir()), [])

    def test_a_moved_hub_cache_and_an_unreachable_hub_start_the_installation(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        installed = pins(self.cache)
        moved = self.root / "moved"
        moved.mkdir()
        fake.failure = httpx.ConnectError("[Errno 8] nodename nor servname provided")
        fake.downloads.clear()
        with mock.patch("huggingface_hub.constants.HF_HUB_CACHE", str(moved)):
            output, _ = self.prepare(chosen)
        self.assertIn(
            f"Could not reach the Hub ({hub.reason(fake.failure)}); "
            f"using the installed {MODEL}@{'a' * 12}.\n",
            output,
        )
        self.assertIn("is already installed", output)
        self.assertEqual(fake.downloads, [])
        self.assertEqual(pins(self.cache), installed)
        self.assertEqual(list(moved.iterdir()), [])

    def test_a_moved_hub_cache_keeps_the_installation_an_update_needs(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        installed = chosen.link.resolve()
        moved = self.root / "moved"
        moved.mkdir()
        fake.publish(DENSE.draft.repo, "e" * 40, lambda p: draft_dir(p, DENSE))
        fake.downloads.clear()
        with mock.patch("huggingface_hub.constants.HF_HUB_CACHE", str(moved)):
            _, warnings = self.prepare(chosen)
        self.assertIn(
            f"Warning: keeping the installed {MODEL}@{'a' * 12}; cannot update it "
            f"({DENSE.draft.repo} moved from {DRAFT_COMMIT[:12]} to {'e' * 12}): "
            f"the Hub cache has no snapshot {'a' * 40} of {MODEL}",
            warnings,
        )
        self.assertEqual(chosen.link.resolve(), installed)
        self.assertEqual(fake.downloads, [])
        self.assertEqual(list(moved.iterdir()), [])

    def test_an_incompatible_draft_is_an_error_not_a_crash(self):
        fake_hub(self, self.cache)
        local = draft_dir(self.root / "draft", DENSE)
        config = json.loads((local / "config.json").read_text())
        layers = {"num_hidden_layers": DENSE.draft.layers + 1}
        (local / "config.json").write_text(json.dumps(config | layers))
        with self.assertRaisesRegex(models.ModelError, "draft configuration"):
            self.prepare(selection(self.root, draft_model=str(local)))

    def test_hub_snapshots_are_pinned_and_old_pins_retired(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        for commit in ("a" * 40, "b" * 40):
            fake.publish(MODEL, commit, lambda p: mlx_target(p, DENSE))
            self.prepare(chosen)
            refs = sorted(
                (
                    self.cache
                    / "models--mlx-community--Qwen3.8-27B-4bit/refs/richengine"
                ).glob("*/*")
            )
            self.assertEqual([ref.name for ref in refs], [commit])
            draft_refs = sorted(
                (
                    self.cache / hub.folder_name(DENSE.draft.repo) / "refs/richengine"
                ).glob("*/*")
            )
            self.assertEqual([ref.name for ref in draft_refs], [DRAFT_COMMIT])
        self.assertEqual(refs[0].parent.name, draft_refs[0].parent.name)
        self.assertEqual(
            assembly.verify(chosen.link)["sources"]["target"]["revision"], "b" * 40
        )

    def test_pins_are_required_before_publishing(self):
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        with (
            mock.patch.object(
                hub, "pin", side_effect=PermissionError(errno.EACCES, "no")
            ),
            self.assertRaises(PermissionError),
        ):
            self.prepare(chosen)
        self.assertFalse(chosen.link.exists())

    def test_pins_change_under_the_lock_and_are_repaired_on_start(self):
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        expected = sorted(["a" * 40, DRAFT_COMMIT])
        pin = hub.pin

        def locked(*arguments):
            with (chosen.models_root / ".install.lock").open("a+b") as lock:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return pin(*arguments)

        with mock.patch.object(hub, "pin", side_effect=locked) as pinned:
            self.prepare(chosen)
        self.assertEqual(pinned.call_count, 2)
        self.assertEqual(pins(self.cache), expected)
        # A verified start restores lost pins.
        for ref in self.cache.glob("*/refs/richengine/*/*"):
            ref.unlink()
        with mock.patch.object(hub, "pin", side_effect=locked):
            self.prepare(chosen)
        self.assertEqual(pins(self.cache), expected)

    def test_a_read_only_cache_leaves_the_installation_usable(self):
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        for ref in self.cache.glob("*/refs/richengine/*/*"):
            ref.unlink()
        with mock.patch.object(
            hub.os, "replace", side_effect=OSError(errno.EROFS, "read only")
        ):
            output, warnings = self.prepare(chosen)
        self.assertIn("is already installed", output)
        self.assertIn("external cache pruning", warnings)
        self.assertEqual(pins(self.cache), [])

    def test_a_packed_draft_installation_is_installed_again(self):
        # Assemblies linked RichEngine-DFlash2's packed drafts before drafts were
        # prepared from their checkpoints; the runtime loads those no more.
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        record = assembly.verify(chosen.link)
        files = {
            name: Path(entry["path"])
            for name, entry in record["files"].items()
            if not name.startswith("draft/")
        }
        packed_repo = "company/RichEngine-DFlash2"
        packed = hub.snapshot(packed_repo, "c" * 40)
        packed.mkdir(parents=True)
        for name in ("config.json", "model.bin", "layer-0.bin"):
            (packed / name).write_text(name)
            files["draft/" + name] = packed / name
        old = record | {
            "sources": record["sources"]
            | {"draft": {"repo": packed_repo, "revision": "c" * 40}},
            "files": {name: assembly.file_record(path) for name, path in files.items()},
        }
        # As the installer that assembled such drafts did, without the check;
        # another installation pins the same draft.
        other = chosen.models_root / "someone/other"
        with (
            models.installation_lock(chosen.models_root),
            mock.patch.object(assembly, "_packed_draft", return_value=False),
        ):
            models.link_selection(
                chosen.link, assembly.build(chosen.models_root, old, files)
            )
            for installation in (chosen.link, other):
                hub.pin(packed, packed_repo, installation)
        fake.requests.clear()
        output, _ = self.prepare(chosen)
        self.assertIn(
            f"Reinstalling {MODEL}: its draft is not a DFlash2 checkpoint", output
        )
        self.assertIn("draft/model.safetensors", assembly.verify(chosen.link)["files"])
        self.assertEqual(fake.requests, [(MODEL, None), (DENSE.draft.repo, None)])
        # The replaced assembly's record names the pins this installation
        # retires; the other installation's pin stays.
        self.assertFalse(hub.pinned(packed, chosen.link).exists())
        self.assertTrue(hub.pinned(packed, other).exists())

    def test_a_damaged_assembly_and_an_unreachable_hub_cost_one_request(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        built = next((chosen.models_root / ".resolved").iterdir())
        (built / "tokenizer/tokenizer.json").unlink()
        fake.failure = httpx.ConnectTimeout("")
        fake.requests.clear()
        output, _ = self.prepare(chosen)
        self.assertIn("Reinstalling " + MODEL, output)
        # The draft's repository is not asked when the Hub did not answer for
        # the target: the commit the Hub cache holds for it stands in.
        self.assertEqual(fake.requests, [(MODEL, None)])
        self.assertEqual(
            assembly.verify(chosen.link)["sources"]["draft"],
            {"repo": DENSE.draft.repo, "revision": DRAFT_COMMIT},
        )

    def test_damaged_assembly_is_rebuilt(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        built = next((chosen.models_root / ".resolved").iterdir())
        (built / "tokenizer/tokenizer.json").unlink()
        fake.downloads.clear()
        output, _ = self.prepare(chosen)
        self.assertIn("Reinstalling " + MODEL, output)
        self.assertIn(f"Rebuilding the damaged {built}", output)
        assembly.verify(built)
        # The cached snapshot is complete; nothing is downloaded again.
        self.assertNotIn(f"{MODEL}/model.safetensors", fake.downloads)

    def test_reinstall_reuses_an_assembly_of_legacy_ctime_digest(self):
        # Assemblies installed before ctime was normalized out of the record
        # are named by a digest of volatile times. Reinstalling one reuses
        # its directory rather than publishing the same installation at the
        # canonical digest, so the packed-cache owner and validation markers
        # the runtime wrote for it keep naming a live assembly.
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        built = chosen.link.resolve()
        record = json.loads((built / "model.json").read_text())
        for entry in record["files"].values():
            entry["ctime_ns"] = 123456789
        encoded = models.json_bytes(record)
        (built / "model.json").write_bytes(encoded)
        legacy = built.parent / hashlib.sha256(encoded).hexdigest()
        built.rename(legacy)
        models.link_selection(chosen.link, legacy)
        self.assertEqual(chosen.link.resolve().name, legacy.name)

        (legacy / "tokenizer/tokenizer.json").unlink()
        output, _ = self.prepare(chosen)
        self.assertIn("Reinstalling " + MODEL, output)
        self.assertEqual(chosen.link.resolve().name, legacy.name)
        assembly.verify(chosen.link)
        # The rebuild writes the normalized record into the reused directory.
        rewritten = json.loads((legacy / "model.json").read_text())
        self.assertEqual({e["ctime_ns"] for e in rewritten["files"].values()}, {0})

    def test_verify_checks_full_content_and_rejects_same_size_changes(self):
        source = self.root / "source"
        source.write_bytes(b"abcd")
        built = self.root / "assembly"
        built.mkdir()
        (built / "weight").symlink_to(source)
        local = {"repo": str(self.root), "revision": None}
        record = {
            "version": 1,
            "model": MODEL,
            "family": DENSE.name,
            "target_format": "mlx-affine",
            "vision_format": "none",
            "sources": {"target": local, "draft": local},
            "files": {"weight": assembly.file_record(source)},
        }
        (built / "model.json").write_text(json.dumps(record))
        assembly.verify(built, full=True)
        source.write_bytes(b"abce")
        with self.assertRaises(models.ModelError):
            assembly.verify(built)
        stat = source.stat()
        record["files"]["weight"].update(
            mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns
        )
        (built / "model.json").write_text(json.dumps(record))
        with self.assertRaisesRegex(models.ModelError, "hash mismatch"):
            assembly.verify(built, full=True)

    def test_verify_rejects_a_record_of_another_shape(self):
        fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        record = json.loads((chosen.link / "model.json").read_text())
        for change in (
            lambda r: r.pop("family"),
            lambda r: r.update(metadata="0" * 64),
            lambda r: r.update(target_format="safetensors"),
            lambda r: r.update(version=True),
            lambda r: r["sources"]["draft"].update(revision="main"),
            lambda r: r["files"]["config.json"].pop("mtime_ns"),
            lambda r: r["files"]["config.json"].update(digest="z" * 64),
            lambda r: r["files"].update({"../escape": r["files"]["config.json"]}),
            lambda r: r["files"].update({".": r["files"]["config.json"]}),
        ):
            changed = json.loads(json.dumps(record))
            change(changed)
            built = self.root / "copy"
            shutil.rmtree(built, ignore_errors=True)
            shutil.copytree(chosen.link, built, symlinks=True)
            (built / "model.json").unlink()
            (built / "model.json").write_text(json.dumps(changed))
            with self.assertRaisesRegex(models.ModelError, "invalid resolved model"):
                assembly.verify(built)

    def test_hub_resolution_pins_one_commit(self):
        fake = FakeHub(self, self.cache)
        fake.publish(MODEL, "a" * 40, lambda p: mlx_target(p, DENSE), branch="v2")
        repo = hub.Repository.resolve(MODEL, "v2")
        self.assertEqual(fake.requests, [(MODEL, "v2")])
        self.assertEqual(repo.revision, "a" * 40)
        self.assertEqual(
            repo.file("config.json"), fake.snapshot(MODEL, "a" * 40) / "config.json"
        )
        self.assertEqual(
            set(repo.download({"model.safetensors"})), {"model.safetensors"}
        )
        fake.publish(MODEL, "b" * 40, lambda p: mlx_target(p, DENSE), branch="v2")
        # The branch moved; the resolved repository still reads its commit.
        self.assertEqual(
            json.loads(repo.file("config.json").read_text())["quantization"]["bits"], 4
        )
        self.assertEqual(repo.revision, "a" * 40)

    def test_only_an_absolute_path_is_a_local_repository(self):
        # A relative path in the working directory is still a Hub repository ID.
        (self.root / MODEL).mkdir(parents=True)
        fake = FakeHub(self, self.cache)
        fake.publish(MODEL, "a" * 40, lambda p: mlx_target(p, DENSE), branch="branch")
        with contextlib.chdir(self.root):
            repo = hub.Repository.resolve(MODEL, "branch")
        self.assertEqual(fake.requests, [(MODEL, "branch")])
        self.assertEqual((repo.directory, repo.revision), (None, "a" * 40))
        local = hub.Repository.resolve(str(self.root / MODEL))
        self.assertEqual((local.directory, local.revision), (self.root / MODEL, None))
        with self.assertRaisesRegex(models.ModelError, "draft directory not found"):
            hub.Repository.resolve(str(self.root / "deleted-draft"))

    def test_unreachable_hub_uses_the_cache_or_explains_access(self):
        fake = FakeHub(self, self.cache)
        fake.failure = http_error(401)
        with self.assertRaisesRegex(
            models.ModelError,
            "cannot resolve owner/private: 401 Client Error.*; set HF_TOKEN .*; "
            "neither this installation nor the Hub cache records a commit "
            "for the default branch",
        ):
            hub.Repository.resolve("owner/private")
        # A branch the cache recorded resolves to its cached snapshot.
        cached_snapshot(
            self.cache, "owner/private", "c" * 40, lambda p: mlx_target(p, DENSE)
        )
        refs = self.cache / "models--owner--private/refs"
        refs.mkdir()
        (refs / "main").write_text("c" * 40)
        repo = hub.Repository.resolve("owner/private")
        self.assertEqual(repo.revision, "c" * 40)
        self.assertIn("model.safetensors", repo.files)
        self.assertIn("401 Client Error", repo.unreachable_reason)
        (refs / "main").write_text("d" * 40)
        with self.assertRaisesRegex(
            models.ModelError, "the Hub cache has no snapshot of " + "d" * 40
        ):
            hub.Repository.resolve("owner/private")

    def test_offline_rebuild_uses_the_recorded_or_pinned_snapshot(self):
        fake = fake_hub(self, self.cache)
        chosen = selection(self.root)
        self.prepare(chosen)
        fake.requests.clear()
        # What huggingface_hub reports for a partial snapshot offline.
        incomplete = IncompleteSnapshotError("incomplete", snapshot_path="")
        with (
            mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True),
            mock.patch("huggingface_hub.snapshot_download", side_effect=incomplete),
        ):
            # A damaged assembly is rebuilt from the commit it recorded,
            (chosen.link / "target/model.safetensors").unlink()
            output, _ = self.prepare(chosen)
            self.assertIn(
                "Could not reach the Hub (HF_HUB_OFFLINE is set); installing "
                f"{MODEL}@{'a' * 12} from the Hub cache.",
                output,
            )
            assembly.verify(chosen.link)
            # a deleted one from the installation's pins,
            shutil.rmtree(chosen.link.resolve())
            self.prepare(chosen)
            self.assertEqual(
                assembly.verify(chosen.link)["sources"]["target"]["revision"],
                "a" * 40,
            )
            # A new selection needs the Hub once for its draft's default branch,
            # which no installation of it records.
            with self.assertRaisesRegex(
                models.ModelError,
                f"cannot resolve {DENSE.draft.repo}: HF_HUB_OFFLINE is set",
            ):
                self.prepare(selection(self.root, revision="a" * 40))
            with self.assertRaisesRegex(
                models.ModelError,
                f"cannot resolve {MODEL}: HF_HUB_OFFLINE is set; neither this "
                "installation nor the Hub cache records a commit for v2",
            ):
                self.prepare(selection(self.root, revision="v2"))
        self.assertEqual(fake.requests, [])

    def test_a_gguf_taken_by_its_ending_is_named_before_it_is_checked(self):
        def repository(root):
            root.mkdir(parents=True)
            (root / "m-UD-Q4_K_M.gguf").write_bytes(b"not a GGUF")
            (root / "m-Q8_0.gguf").touch()

        FakeHub(self, self.cache).publish("owner/model", "a" * 40, repository)
        with (
            contextlib.redirect_stdout(io.StringIO()) as output,
            self.assertRaisesRegex(models.ModelError, "unsupported GGUF header"),
        ):
            upstream.prepare(selection(self.root, "owner/model:Q4_K_M"))
        self.assertIn(
            "No GGUF is named for :Q4_K_M alone; using m-UD-Q4_K_M.gguf, the only "
            "one whose name ends in -Q4_K_M.",
            output.getvalue(),
        )

    def test_hub_failures_reading_a_header_are_model_errors(self):
        def gguf_repository(root):
            root.mkdir(parents=True, exist_ok=True)
            (root / "m-Q4_K_M.gguf").touch()

        for failure, hint in (
            (httpx.ConnectError("connection reset"), False),
            (http_error(401), True),
            (http_error(404), False),
        ):
            with self.subTest(failure=failure):
                fake = FakeHub(self, self.cache)
                fake.publish("owner/model", "a" * 40, gguf_repository)
                # The GGUF header read, before any download.
                with (
                    mock.patch.object(fake, "open", side_effect=failure),
                    self.assertRaises(models.ModelError) as raised,
                ):
                    self.prepare(selection(self.root, "owner/model:Q4_K_M"))
                message = str(raised.exception)
                self.assertTrue(
                    message.startswith("cannot install owner/model:Q4_K_M: "), message
                )
                self.assertIn(" ".join(str(failure).split()), message)
                self.assertEqual("hf auth login" in message, hint)

    def test_a_failed_download_is_reported_without_a_traceback(self):
        fake = fake_hub(self, self.cache)
        fake.download_failure = httpx.ReadTimeout("timed out")
        errors = io.StringIO()
        with (
            contextlib.redirect_stderr(errors),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = models.main(
                [
                    "--models",
                    str(self.root / "fresh"),
                    "--model",
                    MODEL,
                    "--language-only",
                    "prepare",
                ]
            )
        self.assertEqual(code, 1)
        self.assertEqual(
            errors.getvalue(), f"error: cannot install {MODEL}: timed out\n"
        )

    def test_verifying_a_missing_installation_says_so(self):
        for options in ([], ["--language-only"]):
            with self.subTest(options=options):
                errors = io.StringIO()
                with contextlib.redirect_stderr(errors):
                    code = models.main(
                        [
                            "--models",
                            str(self.root),
                            "--model",
                            MODEL,
                            *options,
                            "verify",
                        ]
                    )
                self.assertEqual(code, 1)
                self.assertEqual(
                    errors.getvalue(),
                    f"error: {MODEL} is not installed in {self.root}\n",
                )

    def test_selection_paths_do_not_conflict(self):
        root = Path("/models")
        paths = {
            models.selection_link(root, MODEL),
            models.selection_link(root, MODEL, language_only=True),
            models.selection_link(root, MODEL, revision="old"),
            models.selection_link(root, MODEL, draft_model="mine/draft"),
        }
        self.assertEqual(len(paths), 4)
        # Each is where garbage collection finds the selection links.
        links = {self.root / path.relative_to("/") for path in paths}
        for link in links:
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(self.root)
        self.assertEqual(set(models.selection_links(self.root / "models")), links)


if __name__ == "__main__":
    unittest.main()
