"""Install supported upstream models: a target repository and the draft
trained for its architecture, as an assembly (assembly.py).

The Hub owns downloads and snapshots; this module inspects the target,
selects its components and decides when to follow the Hub, and the native
source adapters own tensor validation and preparation. A target is
identified by its own metadata (a GGUF header or an MLX config), read before
any weight download, and paired with the draft trained for its family
(families.py); names decide only what an incomplete config leaves open.
Every start follows the
target's revision, then its draft's, with one Hub request each, and
publishes a new commit's assembly atomically; the installed assembly starts
when the Hub cannot answer or the new commit cannot be installed.
"""

from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from . import assembly, families, gguf, hub, layout, legacy, local, models, pack

# The tokenizer files an MLX target may supply, linked when present.
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
)


@dataclass(frozen=True)
class Target:
    """What the target repository supplies, known before any weight download."""

    # The record's target_format: "mlx-affine" or "gguf", or a pack.py
    # packed format, which produces a package instead of an assembly.
    format: assembly.TargetFormat | pack.PackedFormat
    # The record's vision_format: "none", "safetensors" or "gguf".
    vision_format: assembly.VisionFormat
    # The configuration that identifies the target's family.
    config: dict
    # Assembly path -> repository file, for every path a repository file
    # serves (the layout in assembly.py). A GGUF's configuration and tokenizer
    # are derived from it at installation instead.
    files: dict[str, str]


def _root_ggufs(files):
    """The GGUF files at a repository's root, named *.gguf as the native
    loader finds a target; subfolders (split BF16, MTP heads) never count."""
    return sorted(n for n in files if "/" not in n and n.endswith(".gguf"))


def _projector_named(name):
    """Whether a root GGUF is named as a vision projector: mmproj-*.gguf, or
    MODEL-mmproj-*.gguf as Prism ML names theirs."""
    return "mmproj" in Path(name).stem.lower()


def _imatrix_named(name):
    """Whether a root GGUF is a quantization's importance matrix, not a
    model: the *.imatrix.gguf GGUF converters ship beside their quants."""
    return Path(name).stem.lower().endswith(".imatrix")


def _draft_named(name):
    """Whether a root GGUF is a draft or MTP head published beside its
    target (ggml-org's dspark-*, dflash-* and mtp-* artifacts), never the
    target itself."""
    return Path(name).stem.lower().split("-", 1)[0] in {
        "dflash",
        "dflash2",
        "dspark",
        "mtp",
    }


def _stem_words(name):
    """A GGUF stem as the tokens a repository separates with - or .:
    X-Q4_K_M and X.i1-Q4_K_M both end in a Q4_K_M word."""
    return re.split(r"[-.]", Path(name).stem)


def select_gguf(files, variant):
    """The target GGUF among a repository's root files, and whether it was
    taken by its -VARIANT ending from several, which the caller reports.
    :VARIANT names the file whose name is the model name all of them share,
    then -VARIANT (X-Q4_K_M for Q4_K_M, not X-UD-Q4_K_M); failing that, the
    only file whose name ends in -VARIANT or .VARIANT. A repository of one
    GGUF names no variant apart from its model, so its one match needs no
    report. Without :VARIANT, the preferred default. Anything else is an
    error listing the candidates."""
    candidates = [
        n
        for n in _root_ggufs(files)
        if not _projector_named(n) and not _imatrix_named(n) and not _draft_named(n)
    ]
    if variant is None:
        if len(candidates) == 1:
            return candidates[0], False
        # A Quantization-Aware Distillation build is the default where the
        # repository ships one: its distilled weights preserve the logit
        # margins a draft was trained against, which plain quants lose.
        # QAD-Q4_0 is the preferred build; of several QADs it wins, and one
        # of another kind still defaults.
        qad = [n for n in candidates if "-qad-" in Path(n).stem.lower()]
        preferred = [n for n in qad if Path(n).stem.lower().endswith("-qad-q4_0")]
        if len(preferred) == 1:
            return preferred[0], False
        if len(qad) == 1:
            return qad[0], False
        choice = "select a GGUF with OWNER/REPO:VARIANT"
    else:
        parts = [_stem_words(name) for name in candidates]
        shared = len(os.path.commonprefix(parts))
        wanted = tuple(word.lower() for word in re.split(r"[-.]", variant))
        exact = [
            name
            for name, words in zip(candidates, parts, strict=True)
            if tuple(word.lower() for word in words[shared:]) == wanted
        ]
        if len(exact) == 1:
            return exact[0], False
        ending = [
            name
            for name, words in zip(candidates, parts, strict=True)
            if tuple(word.lower() for word in words[-len(wanted) :]) == wanted
        ]
        if len(ending) == 1:
            return ending[0], len(candidates) > 1
        choice = "no single GGUF matches :" + variant
    listed = ", ".join(candidates) or "none"
    raise models.ModelError(f"{choice} (files in the repository root: {listed})")


_SPLIT_GGUF = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$")


def _target_ggufs(files):
    """The installable target GGUF paths: root files as before, and files one
    directory down, where publishers keep quantization variants. Deeper
    directories, projectors, importance matrices and draft heads never count."""
    names = []
    for name in sorted(files):
        if not name.endswith(".gguf") or name.count("/") > 1:
            continue
        if _projector_named(name) or _imatrix_named(name) or _draft_named(name):
            continue
        names.append(name)
    return names


def _logical_gguf_name(name):
    """A split GGUF part's logical model name: NAME-00001-of-00002.gguf is
    NAME.gguf; every other name is itself."""
    match = _SPLIT_GGUF.match(name)
    return match.group(1) + ".gguf" if match else name


def _gguf_file_groups(files):
    """The target GGUFs of a repository as complete shard groups, keyed by
    their logical name. Every part of NAME-0000K-of-0000N must be present
    exactly once, in the same directory."""
    grouped = {}
    for name in _target_ggufs(files):
        match = _SPLIT_GGUF.match(name)
        if not match:
            grouped.setdefault(name, {})[1] = name
            continue
        logical, index, count = match.group(1), int(match.group(2)), int(match.group(3))
        entry = grouped.setdefault(logical + ".gguf", {})
        if index in entry:
            raise models.ModelError("duplicate GGUF split part: " + name)
        entry[index] = name
        entry[0] = count
    groups = {}
    for logical, parts in grouped.items():
        count = parts.get(0, 1)
        names = [parts.get(index) for index in range(1, count + 1)]
        indices = [index for index in parts if index != 0]
        if count < 1 or sorted(indices) != list(range(1, count + 1)) or not all(names):
            raise models.ModelError("incomplete GGUF split: " + logical)
        groups[logical] = names
    return groups


def _select_gguf_group(files, variant):
    """The complete file list of the selected target GGUF, whether one file or
    a split set. Selection uses each group's logical name, so :IQ3_XXS names
    IQ3_XXS/MODEL-IQ3_XXS-00001-of-00002.gguf and its following parts."""
    groups = _gguf_file_groups(files)
    logical_names = sorted(groups)
    candidates = logical_names
    if variant is None:
        if len(candidates) == 1:
            return groups[candidates[0]], candidates[0], False
        qad = [n for n in candidates if "-qad-" in Path(n).stem.lower()]
        preferred = [n for n in qad if Path(n).stem.lower().endswith("-qad-q4_0")]
        if len(preferred) == 1:
            return groups[preferred[0]], preferred[0], False
        if len(qad) == 1:
            return groups[qad[0]], qad[0], False
        choice = "select a GGUF with OWNER/REPO:VARIANT"
    else:
        parts = [_stem_words(name) for name in candidates]
        shared = len(os.path.commonprefix(parts)) if parts else 0
        wanted = tuple(word.lower() for word in re.split(r"[-.]", variant))
        exact = [
            name
            for name, words in zip(candidates, parts, strict=True)
            if tuple(word.lower() for word in words[shared:]) == wanted
        ]
        if len(exact) == 1:
            return groups[exact[0]], exact[0], False
        ending = [
            name
            for name, words in zip(candidates, parts, strict=True)
            if tuple(word.lower() for word in words[-len(wanted) :]) == wanted
        ]
        if len(ending) == 1:
            return groups[ending[0]], ending[0], len(candidates) > 1
        choice = "no single GGUF matches :" + variant
    listed = ", ".join(candidates) or "none"
    raise models.ModelError(f"{choice} (GGUF candidates: {listed})")


def _read_split_metadata(repo, names):
    """The first GGUF part's metadata with every part's tensor table merged.
    Split metadata must agree on count and architecture; tensor names must be
    disjoint. Only headers are read."""
    headers = []
    for name in names:
        with repo.open(name) as stream:
            headers.append(gguf.Metadata(stream, tensors=True))
    first = headers[0]
    count = int(first.values.get("split.count", 1))
    architecture = first.values.get("general.architecture")
    if count != len(names):
        raise models.ModelError("GGUF split count does not match its files")
    merged_tensors = {}
    merged_dims = {}
    for index, (name, header) in enumerate(zip(names, headers, strict=True)):
        if int(header.values.get("split.no", 0)) != index:
            raise models.ModelError("GGUF split parts are out of order: " + name)
        if int(header.values.get("split.count", 1)) != count:
            raise models.ModelError("GGUF split counts disagree: " + name)
        # Continuation parts may omit general.architecture (llama.cpp writes
        # the model keys in part zero alone); a contradictory one is invalid.
        if header.values.get("general.architecture", architecture) != architecture:
            raise models.ModelError("GGUF split architectures disagree: " + name)
        if overlap := set(merged_tensors) & set(header.tensors):
            raise models.ModelError("duplicate GGUF tensor across split parts: " + sorted(overlap)[0])
        merged_tensors.update(header.tensors)
        merged_dims.update(header.tensor_dims)
    first.tensors = merged_tensors
    first.tensor_dims = merged_dims
    return first


# The tensor types each projector kind may carry. qwen3vl_merger ships BF16,
# or F32 which preparation converts only where every value is exact — the
# tower runs in BF16 and preparation never rounds a weight: F16 has a
# narrower exponent than BF16, so an F16 projector has already rounded small
# weights, as a quantized one has. lfm3vl quantizes its blocks (Q8_0 with F32
# norms and depthwise kernels, F16 patch embeddings); the weights are already
# rounded, and the loader dequantizes into the same BF16 image. nemotron_omni
# ships F32 tables, norms and biases beside BF16 matrices; its loader rounds
# those F32 values once into the BF16 tower image.
PROJECTOR_TYPES = {
    "qwen3vl_merger": {"BF16", "F32"},
    "lfm3vl": {"Q8_0", "F16", "F32", "BF16"},
    "nemotron_omni": {"BF16", "F32"},
}


def select_vision(repo):
    """The name and header of the GGUF repository's vision projector, chosen
    by content among its root GGUF files named mmproj, whatever the publisher
    calls them: a clip model of a supported projector kind whose tensor types
    are the ones it loads with (PROJECTOR_TYPES); BF16 is preferred where two
    precisions could describe the same tower. Each header costs a few range
    requests."""
    usable, found = {"BF16": [], "F32": [], "quantized": []}, []
    for name in filter(_projector_named, _root_ggufs(repo.files)):
        with repo.open(name) as stream:
            header = gguf.Metadata(stream, tensors=True)
        architecture = header.values.get("general.architecture")
        types = {
            gguf.TENSOR_TYPES.get(kind, f"type {kind}")
            for kind in header.tensors.values()
        }
        found.append(f"{name} ({architecture}: {', '.join(sorted(types))})")
        if architecture != "clip":
            continue
        projector = header.values.get("clip.projector_type") or header.values.get(
            "clip.vision.projector_type"
        )
        accepted = PROJECTOR_TYPES.get(projector, set())
        if not types or not types <= accepted:
            continue
        if projector == "lfm3vl":
            # BF16 still wins where two precisions describe the omni tower;
            # quantized projectors pool below it.
            usable["BF16" if "BF16" in types else "quantized"].append(
                (name, header)
            )
        else:
            usable["BF16" if "BF16" in types else "F32"].append((name, header))
    for precision, projectors in usable.items():
        if len(projectors) == 1:
            return projectors[0]
        if projectors:
            raise models.ModelError(
                f"several {precision} vision projectors, "
                + ", ".join(name for name, _ in projectors)
                + ", describe no single tower; use --language-only to serve text only"
            )
    raise models.ModelError(
        "the GGUF repository has no supported vision projector ("
        + ("; ".join(found) or "no GGUF named mmproj")
        + "); use --language-only to serve text only"
    )


def _jsonable(value):
    """A signature value as record JSON states it: tuples as lists."""
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


# The quantizations publishers ship their qwen4exp MTP sidecars in, in the
# order one stands in when the target's own quant has none: the draft's
# acceptance depends little on its quantization, so the better precision
# wins after the exact match.
_MTP_SIDECAR_PREFERENCE = ("Q8_0", "Q4_0", "BF16")


def _mtp_sidecar(repo, header, family, logical_name):
    """The repository file of the mtp-*.gguf sidecar matching a qwen4exp
    target, when the family binds the embedded NextN block as its draft and
    the selected GGUF ships no such block: ggml-org's Qwen4-35B-A3B quants
    publish the block as a separate file, which the runtime plans with the
    embedded block's image (it keeps the trunk's blk.<layers> numbering).
    None when the block is embedded, the family binds another draft without
    an MTP fallback or no sidecar serves the target. A sidecar is data for
    the draft alone, so a missing or unusable one warns rather than failing
    the install; the variant then serves with the Null draft as before."""
    if (
        (family.draft is not None and not family.mtp_fallback)
        or gguf.text_architecture(header) != "qwen4exp"
    ):
        return None
    layers = gguf.loaded_layers(header, "qwen4exp")
    nextn = f"blk.{layers}.nextn.eh_proj.weight"
    if header.values.get("qwen4exp.nextn_predict_layers", 0) and nextn in header.tensors:
        return None
    candidates = {}
    for name in sorted(repo.files):
        if not name.endswith(".gguf") or name.count("/") > 1:
            continue
        stem = Path(name).stem
        if stem.lower().split("-", 1)[0] != "mtp":
            continue
        candidates.setdefault(stem.split("-")[-1].upper(), name)
    if not candidates:
        models.warn(
            f"{repo.name} ships no MTP sidecar for {logical_name}, whose GGUF "
            "lacks the embedded NextN block; the MTP draft is unavailable for "
            "this variant"
        )
        return None
    wanted = Path(logical_name).stem.split("-")[-1].upper()
    ordered = []
    if wanted in candidates:
        ordered.append(candidates[wanted])
    for quant in _MTP_SIDECAR_PREFERENCE:
        if quant in candidates and candidates[quant] not in ordered:
            ordered.append(candidates[quant])
    if not ordered:
        models.warn(
            f"no MTP sidecar matches {logical_name} "
            f"(found: {', '.join(sorted(candidates))}); "
            "the MTP draft is unavailable for this variant"
        )
        return None
    # Each candidate's own header costs a few range requests and saves a
    # download: the block must sit at the trunk end's layer index with the
    # architecture the target's image plan reads, in tensor types the
    # planner accepts (its hyper injection rows dequantize only Q8_0/Q4_K,
    # which rules a Q4_0 sidecar out).
    unusable = []
    for name in ordered:
        try:
            with repo.open(name) as stream:
                sidecar = gguf.Metadata(stream, tensors=True)
        except models.ModelError as error:
            models.warn(f"cannot read the MTP sidecar {name}: {error}")
            continue
        if (
            sidecar.values.get("general.architecture") == "qwen4exp"
            and nextn in sidecar.tensors
            and not any(
                gguf.TENSOR_TYPES.get(kind) not in {"F32", "F16", "BF16", "Q8_0", "Q4_K"}
                for stem in ("hc_attn", "hc_ffn")
                for kind in [sidecar.tensors.get(f"blk.{layers}.{stem}_down_inject.weight")]
                if kind is not None
            )
        ):
            if wanted in candidates and name == candidates[wanted]:
                print(f"Selected the MTP sidecar {models.accent(name)}.", flush=True)
            else:
                print(
                    f"Note · no usable MTP sidecar in {wanted}; using "
                    f"{models.accent(name)} — the draft's quantization need not "
                    "match the target's.",
                    flush=True,
                )
            return name
        unusable.append(name)
    models.warn(
        f"no usable MTP sidecar for {logical_name} "
        f"(rejected: {', '.join(unusable)}); "
        "the MTP draft is unavailable for this variant"
    )
    return None


def inspect_target(repo, variant, language_only):
    """What the target repository supplies, from metadata alone: a GGUF
    header read by range requests, or an MLX config and shard index. A
    :VARIANT names a GGUF, and so does a repository without a safetensors
    checkpoint."""
    if variant is not None or not any(n.endswith(".safetensors") for n in repo.files):
        return _gguf_target(repo, variant, language_only)
    return _mlx_target(repo, language_only)


def _gguf_target(repo, variant, language_only):
    shard_names, logical_name, by_ending = _select_gguf_group(repo.files, variant)
    name = logical_name
    if by_ending:
        print(
            f"No GGUF is named for {models.accent(':' + variant)} alone; using "
            f"{models.accent(name)}, the only one whose name ends in -{variant}.",
            flush=True,
        )
    if variant and variant.lower() == "q4_k_m" and any(
        Path(n).stem.lower().endswith("-qad-q4_0") for n in _root_ggufs(repo.files)
    ):
        print(
            "Note · Q4_K_M requested; QAD-Q4_0 offers the same class at "
            f"better quality — {models.accent(repo.name + ':QAD-Q4_0')}",
            flush=True,
        )
    header = _read_split_metadata(repo, shard_names)
    config = gguf.model_config(header)
    # The family bounds the layers whose tensors the screening lists; one the
    # runtime serves text-only is installed so whatever the selection asked.
    # The names hint the fields a GGUF omits (router_aux_loss_coef).
    family = families.family_for(
        config,
        name=f"{repo.name} {name} {header.values.get('general.name', '')}",
    )
    language_only = language_only or not family.vision
    if pack.packable(config) and (
        header.values.get("general.architecture")
        not in gguf.PACKED_AND_GGUF_ARCHS
    ):
        # The runtime has no gemma4/diffusion_gemma GGUF tensor map; the
        # safetensors checkpoint is packed at installation instead.
        packed_repos = [
            repo_id
            for f in families.FAMILIES
            if f.defaults.packed_format
            for repo_id in f.repos
        ]
        raise models.ModelError(
            "this model loads from packed files only; install its safetensors "
            f"checkpoint ({' or '.join(packed_repos)}), not a GGUF"
        )
    gguf.require_loadable(header)
    files = {
        layout.TARGET + "/" + Path(part).name: part
        for part in shard_names
    }
    # A qwen4exp GGUF without the embedded NextN block pairs with the
    # repository's mtp-*.gguf sidecar, linked as the assembly's draft; the
    # file rides the target repository's revision, so it needs no draft
    # source of its own.
    if sidecar := _mtp_sidecar(repo, header, family, logical_name):
        files[layout.DRAFT + "/" + Path(sidecar).name] = sidecar
    if not language_only:
        files[layout.GGUF_VISION], vision_header = select_vision(repo)
        _validate_processor(gguf.processor_config(vision_header), family)
        config["vision_config"] = gguf.vision_config(vision_header)
        # The omni mmproj's shared lfm3a encoder; absent sections leave the
        # config without an audio_config key and the model text/vision only.
        if audio := gguf.audio_config(vision_header):
            config["audio_config"] = audio
        # The same file's lfm3a_gen speech decoder, when it carries one.
        if speech := gguf.speech_config(vision_header):
            config["speech_config"] = speech
    print(f"Selected {models.accent(name)} from {repo.name}.", flush=True)
    return Target("gguf", "none" if language_only else "gguf", config, files)


def _mlx_target(repo, language_only):
    required = {"config.json", "tokenizer.json", "tokenizer_config.json"}
    if missing := required - repo.files:
        raise models.ModelError(
            f"target repository {repo.name} is missing: {', '.join(sorted(missing))}. "
            "Configuration, tokenizer and processor must come from the target "
            "repository."
        )
    if not language_only and "preprocessor_config.json" not in repo.files:
        # A family the runtime serves text-only asks no processor; deciding
        # reads the config by range request, so a refusal downloads nothing.
        # Anything unreadable asks for the processor as any repository does.
        try:
            with repo.open("config.json") as stream:
                text_only = not families.family_for(
                    json.load(stream), name=repo.name
                ).vision
        except (models.ModelError, ValueError, OSError):
            text_only = False
        if not text_only:
            # --language-only drops the processor requirement and no other.
            raise models.ModelError(
                f"target repository {repo.name} is missing: preprocessor_config.json. "
                "Configuration, tokenizer and processor must come from the target "
                "repository; use --language-only to serve text only."
            )
        language_only = True
    config = models.read_json(repo.file("config.json"))
    if pack.packable(config):
        return _packed_target(repo, config)
    # MLX states its quantization under "quantization"; a transformers
    # quantization_config alone describes another method (GPTQ, AWQ, ...).
    # What the runtime loads is the affine matrix — uniform Q4/64 and the
    # oMLX oQ matrix of 2-8 bits over groups of 64 or 128, per module or
    # globally (local.quantization_support); a module with no entry keeps
    # its float weight.
    if reason := local.quantization_support(config):
        ggufs = [
            n
            for n in _root_ggufs(repo.files)
            if not _projector_named(n) and not _imatrix_named(n) and not _draft_named(n)
        ]
        hint = (
            f"; select one with {repo.name}:VARIANT ({', '.join(ggufs)})"
            if ggufs
            else ""
        )
        raise models.ModelError(
            "this model requires an MLX affine checkpoint (2-8 bit, "
            f"group 64/128) or a supported GGUF{hint}: {reason}"
        )
    # A family the runtime serves text-only takes no tower, whether or not
    # the repository describes one; _install resolves the family again.
    family = families.family_for(config, name=repo.name)
    language_only = language_only or not family.vision
    files = {
        path: "config.json"
        for path in (
            "config.json",
            layout.TARGET + "/config.json",
            layout.TOKENIZER + "/config.json",
        )
    }
    files |= {layout.TOKENIZER + "/" + n: n for n in TOKENIZER_FILES if n in repo.files}
    if not language_only:
        _validate_processor(models.read_json(repo.file("preprocessor_config.json")), family)
        shards = _weight_files(repo, "vision_tower.")
        if not shards:
            raise models.ModelError(
                f"{repo.name} has no vision tower; use --language-only to serve text only"
            )
        files[layout.VISION + "/config.json"] = "config.json"
        files |= {layout.VISION + "/" + n: n for n in shards}
    files |= {layout.TARGET + "/" + n: n for n in _weight_files(repo)}
    return Target(
        "mlx-affine", "none" if language_only else "safetensors", config, files
    )


def _packed_target(repo, config):
    """The packed-only target (Gemma 4): the safetensors checkpoint and the
    tokenizer the installer packs (install/pack.py). The runtime loads no
    GGUF or MLX source for it; a repository with no safetensors checkpoint
    cannot be installed."""
    files = {"config.json": "config.json"}
    files |= {name: name for name in TOKENIZER_FILES if name in repo.files}
    if "model.safetensors.index.json" in repo.files:
        files["model.safetensors.index.json"] = "model.safetensors.index.json"
    files |= {name: name for name in _weight_files(repo)}
    return Target(pack.target_format(config)[1], "none", config, files)


def _weight_files(repo, prefix=""):
    """The checkpoint's shards holding a tensor whose name starts with prefix."""
    if "model.safetensors.index.json" in repo.files:
        index = models.read_json(repo.file("model.safetensors.index.json"))
        weights = index.get("weight_map")
        if not isinstance(weights, dict) or not weights:
            raise models.ModelError("invalid safetensors shard index")
        if not all(isinstance(name, str) for name in weights.values()):
            raise models.ModelError("invalid safetensors shard filename")
        names = {file for tensor, file in weights.items() if tensor.startswith(prefix)}
    elif "model.safetensors" in repo.files:
        # One file: its header says whether it holds such a tensor.
        holds = not prefix or any(
            tensor.startswith(prefix)
            for tensor in _safetensors_tensors(repo, "model.safetensors")
        )
        names = {"model.safetensors"} if holds else set()
    else:
        raise models.ModelError("model has no safetensors checkpoint")
    if not all(
        name in repo.files and "/" not in name and name.endswith(".safetensors")
        for name in names
    ):
        raise models.ModelError("checkpoint has missing or unsupported shards")
    return names


def _safetensors_tensors(repo, name):
    """The tensor names in a safetensors file's header: its length (8 bytes,
    little-endian), then a JSON object, read on demand, without a download."""
    with repo.open(name) as stream:
        size = int.from_bytes(stream.read(8), "little")
        # The native checkpoint reader's bound on one header.
        if not 2 <= size <= 1 << 20:
            raise models.ModelError(f"invalid safetensors header in {name}")
        try:
            header = json.loads(stream.read(size))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise models.ModelError(f"invalid safetensors header in {name}") from error
    if not isinstance(header, dict):
        raise models.ModelError(f"invalid safetensors header in {name}")
    return set(header) - {"__metadata__"}


def _validate_processor(config, family):
    """A processor configuration must match the vision spec the family's
    file declares (serving.vision) — the same spec server/images.py
    prepares to. Asking for another is rejected before any download; it is
    not installed, since nothing reads it."""
    spec = (family.serving or {}).get("vision", {})
    expected = {
        "patch_size": spec.get("patch_size", 16),
        "temporal_patch_size": spec.get("temporal_patch_size", 2),
        "merge_size": spec.get("merge_size", 2),
        "image_mean": spec.get("image_mean", [0.5, 0.5, 0.5]),
        "image_std": spec.get("image_std", [0.5, 0.5, 0.5]),
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise models.ModelError("unsupported vision preprocessing configuration")


def _offline() -> bool:
    """Whether this installer process is forbidden to download."""
    return os.environ.get("HF_HUB_OFFLINE", "").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _abandoned_thin_without_valid_cache(link) -> bool:
    """Whether link records abandoned thin payloads and no currently valid cache."""
    try:
        record = models.read_json(link / layout.ASSEMBLY_RECORD)
    except models.ModelError:
        return False
    if record.get("thin") is not True:
        return False
    files = record.get("files")
    abandoned = isinstance(files, dict) and any(
        assembly.thin_payload_name(name) and assembly.abandoned_file_record(entry)
        for name, entry in files.items()
    )
    return abandoned and not assembly.thin_cache_valid(link)


def _thin_redownload_message():
    return (
        "the thin packed cache is missing, corrupt, or incompatible with this "
        "engine, and its abandoned target payload is not available locally; "
        "the payload must be downloaded again, but "
        "HF_HUB_OFFLINE is set. Connect to the network and serve the model "
        "once without --offline."
    )


def prepare(selection):
    """Start selection's model, installing what it needs.

    Every start resolves the target's revision, then the default branch of
    its draft's repository, with one Hub request each (hub.Repository.resolve
    decides when none is made). The installed assembly of those commits
    starts; a new commit is installed and published atomically; when the Hub
    cannot answer, or a new commit cannot be installed, the verified
    installation starts instead. A legacy RichEngine package is installed by
    legacy.prepare."""
    kind = models.installation_kind(selection.link)
    if kind == models.PACKAGE:
        if pack.is_built(selection.link):
            _prepare_packed(selection, pack.manifest_of(selection.link))
        else:
            legacy.prepare(selection)
        return
    installed = None
    thin_redownload_required = False
    if kind == models.ASSEMBLY:
        try:
            installed = assembly.verify(selection.link)
        except (models.ModelError, OSError) as error:
            thin_redownload_required = _abandoned_thin_without_valid_cache(
                selection.link
            )
            print(f"Reinstalling {models.accent(selection.model)}: {error}", flush=True)
    installed_commit = installed and installed["sources"][layout.TARGET]["revision"]
    try:
        target = hub.Repository.resolve(
            selection.repo_id,
            selection.revision,
            installation=selection.link,
            installed=installed_commit,
        )
    except models.ModelError as error:
        if thin_redownload_required and _offline():
            raise models.ModelError(_thin_redownload_message()) from error
        raise
    if installed is None and _is_legacy_package(target, selection.model):
        legacy.prepare(selection)
    elif installed is not None and target.revision == installed_commit:
        _start_installed(selection, target, installed)
    else:
        _install_commit(selection, target, installed)


def _prepare_packed(selection, installed):
    """Prepare a selection already installed as a locally packed package: the
    recorded commit's package stands when the Hub cannot answer or names the
    same revision; a moved target is packed again by _install."""
    recorded = installed["sources"][layout.TARGET]
    target = hub.Repository.resolve(
        selection.repo_id,
        selection.revision,
        installation=selection.link,
        installed=recorded["revision"],
    )
    if target.unreachable_reason or target.revision == recorded["revision"]:
        if target.unreachable_reason:
            print(
                f"Could not reach the Hub ({target.unreachable_reason}); "
                f"using the installed {selection.repo_id}@{recorded['revision'][:12]}.",
                flush=True,
            )
        try:
            pack.verify(selection.link)
        except (models.ModelError, OSError) as error:
            print(f"Repacking {models.accent(selection.model)}: {error}", flush=True)
        else:
            pack.retire_source_pins(selection.link, installed)
            print(
                f"RichEngine model {models.accent(selection.model)} is already "
                f"installed in {models.dim(selection.link)}",
                flush=True,
            )
            return
    else:
        print(
            f"{models.accent(selection.repo_id)} moved from "
            f"{models.dim(recorded['revision'][:12])} "
            f"to {models.dim(target.revision[:12])}; repacking.",
            flush=True,
        )
    _install(selection, target, None)


def _is_legacy_package(repo, model):
    """Whether the target repository is a legacy RichEngine package, whose
    manifest.json names a package format."""
    if "manifest.json" not in repo.files:
        return False
    with hub.as_model_errors(f"cannot install {model}"):
        manifest = models.read_json(repo.file("manifest.json"))
    return legacy.is_package_manifest(manifest)


def _start_installed(selection, target, installed):
    """Start the verified installation of the target's commit, assembled again
    first when its draft moved or this release changes it (_changes). The
    draft's repository is asked only when the Hub answered for the target, so
    a commit revision holds its draft too. The installation's links name its
    files; only assembling it again reads the commits' snapshots in the
    current Hub cache."""
    if target.unreachable_reason:
        print(
            f"Could not reach the Hub {models.dim('(' + target.unreachable_reason + ')')}; "
            f"using the installed {models.accent(selection.repo_id)}"
            f"{models.dim('@' + target.revision[:12])}.",
            flush=True,
        )
    recorded = installed["sources"][layout.TARGET]
    family = families.named(installed["family"])
    draft = family and _resolve_draft(family, selection, installed, target)
    if draft and draft.unreachable_reason:
        print(
            f"Could not reach the Hub {models.dim('(' + draft.unreachable_reason + ')')}; "
            f"using the installed draft {models.accent(_at(draft))}.",
            flush=True,
        )
    if changes := _changes(installed, family, draft):
        print(
            f"Updating {models.accent(selection.model)}: {'; '.join(changes)}.",
            flush=True,
        )
        with _keeping_installation(
            selection, installed, f"update it ({'; '.join(changes)})"
        ):
            _install(selection, hub.Repository.recorded(recorded), installed, draft)
        return
    if (replaced := _retain_installed(selection)) is None:
        print(
            f"RichEngine model {models.accent(selection.model)} is already "
            f"installed in {models.dim(selection.link)}",
            flush=True,
        )
        return
    # A concurrent installation replaced or damaged the assembly after it was
    # verified: no verified installation is left to keep.
    print(f"Reinstalling {models.accent(selection.model)}: {replaced}", flush=True)
    _install(selection, hub.Repository.recorded(recorded), installed, draft)


def _install_commit(selection, target, installed):
    """Install a commit of the target this selection has not installed; a
    verified installation of another commit is kept if that fails."""
    if target.unreachable_reason:
        print(
            f"Could not reach the Hub {models.dim('(' + target.unreachable_reason + ')')}; "
            f"installing {models.accent(selection.repo_id)}"
            f"{models.dim('@' + target.revision[:12])} from the Hub cache.",
            flush=True,
        )
    elif installed is not None:
        # A local-directory source records no commit to move from.
        recorded = installed["sources"][layout.TARGET]["revision"]
        if recorded is not None:
            print(
                f"{models.accent(selection.repo_id)} moved from "
                f"{models.dim(recorded[:12])} "
                f"to {models.dim(target.revision[:12])}.",
                flush=True,
            )
    if installed is None:
        _install(selection, target, None)
        return
    with _keeping_installation(
        selection, installed, f"install {selection.repo_id}@{target.revision}"
    ):
        _install(selection, target, installed)


@contextmanager
def _keeping_installation(selection, installed, attempt):
    """Run the block; if it fails, start the verified installation instead,
    with a warning naming the attempt that failed."""
    try:
        yield
    except (models.ModelError, OSError) as error:
        commit = installed["sources"][layout.TARGET]["revision"]
        models.warn(
            f"keeping the installed {selection.repo_id}@{commit[:12]}; "
            f"cannot {attempt}: {error}"
        )
        if _retain_installed(selection) is not None:
            raise


def _retain_installed(selection):
    """Verify the installation again under the installation lock, where a
    concurrent installation may have replaced it since it was read, and
    repair its pins. None when it verifies, else why it does not."""
    with models.installation_lock(selection.models_root):
        try:
            installed = assembly.verify(selection.link)
        except (models.ModelError, OSError) as error:
            return error
        dropped = assembly.drop_thin_sources(selection.link, selection.models_root)
        if dropped:
            from . import gc as hub_gc

            print(
                f"thin: dropped {dropped} payload links, packed cache at "
                f"{hub_gc.packed_cache_dir()}",
                flush=True,
            )
        assembly.retire_thin_source_pin(selection.link, installed)
        hub.repair_pins(selection.link, assembly.pins(installed, selection.link))
    return None


def _gc_hint(models_root):
    """Point at `disk gc` when the Hub cache holds collectable weight;
    never deletes on its own — the cache is shared with other tools."""
    try:
        from . import gc as hub_gc

        hint = hub_gc.reclaimable_hint(models_root)
        if hint:
            print(models.dim(hint), flush=True)
    except Exception:
        pass


def _install(selection, repo, installed, draft=None):
    """Assemble repo's target and its draft, and publish the assembly at the
    selection link. draft is the draft's repository as this start resolved
    it, or None to resolve it here, asking the Hub only when it answered for
    repo."""
    # Every Hub request (header reads, downloads) happens here.
    with hub.as_model_errors(f"cannot install {selection.model}"):
        target = inspect_target(repo, selection.variant, selection.language_only)
        family = families.family_for(target.config, name=repo.name)
        if draft is None:
            draft = _resolve_draft(family, selection, installed, repo)
        draft, files = _draft(family, installed, draft)
        print(
            f"Installing {models.accent(selection.model)} as "
            f"{models.accent(family.name)} {models.dim('(' + target.format + ')')}; "
            f"draft {models.accent(draft.name) if draft else models.dim('none')}; "
            f"vision {models.dim('disabled') if target.vision_format == 'none' else 'enabled'}.",
            flush=True,
        )
        downloaded = repo.download(set(target.files.values()))
    if selection.thin and target.format != "mlx-affine":
        raise models.ModelError("--thin requires an MLX affine target")
    # Mixed-quantization oQ targets thin as uniform ones do: the installer's
    # packed-manifest.json preserves the tensor index, and the runtime
    # replans the per-module specs from it and config.json after the payload
    # is dropped. The boundary is the planner's, not the format's: the
    # registry's arch hooks must keep planning from the resolver alone.
    if target.format in pack.TARGET_FORMATS:
        # The packed-only target: quantize and write the package the
        # runtime loads, under the lock as every models-root write is.
        selection.models_root.mkdir(parents=True, exist_ok=True)
        with models.installation_lock(selection.models_root):
            pack.install(
                selection, family, target.config, repo, downloaded, draft, files
            )
        print(
            f"Installed verified RichEngine model {models.accent(selection.model)} "
            f"in {models.dim(selection.link)}",
            flush=True,
        )
        _gc_hint(selection.models_root)
        return
    files |= {path: downloaded[name] for path, name in target.files.items()}
    # The record self-describes: the resolved signature and serving contract
    # ride beside the family name, so an assembly stays legible to releases
    # whose families differ and the server needs no code lookup to serve it.
    record = {
        "version": 1,
        "model": selection.model,
        "family": family.name,
        "signature": {key: _jsonable(value) for key, value in family.signature},
        "serving": family.serving or {},
        "target_format": target.format,
        "vision_format": target.vision_format,
        "sources": {layout.TARGET: repo.identity()}
        | ({layout.DRAFT: draft.identity()} if draft else {}),
    }
    models_root = selection.models_root
    models_root.mkdir(parents=True, exist_ok=True)
    # Everything written under the models root is written under the lock.
    print(
        models.dim("Linking weights into the model store (may copy across volumes)…"),
        flush=True,
    )
    with models.installation_lock(models_root):
        files = assembly.materialize_files(models_root, files)
        if selection.thin and target.format == "mlx-affine":
            record["thin"] = True
            files = assembly.add_thin_documents(models_root, files)
        if target.format == "gguf":
            record["metadata"], derived = assembly.derived_metadata(models_root, files)
            files |= derived
        # One record per linked file, however many assembly paths link it.
        records = {path: assembly.file_record(path) for path in set(files.values())}
        record["files"] = {name: records[path] for name, path in sorted(files.items())}
        # A new installation requires its pins before it is published; its
        # older pins are retired once it is, in the repositories the
        # assembly it replaces linked too.
        pins = [
            hub.pin(snapshot, repo_id, selection.link)
            for snapshot, repo_id in assembly.pins(record)
        ]
        replaced = [
            hub.pinned(snapshot, selection.link)
            for snapshot, _ in assembly.recorded_pins(selection.link)
        ]
        models.link_selection(
            selection.link, assembly.build(models_root, record, files)
        )
        hub.retire_other_pins(pins, replaced)
        assembly.collect_garbage(models_root)
    if record.get("thin") is True:
        print(
            "thin: payload links stay until the first successful serve validates "
            "the packed cache; the next start drops them.",
            flush=True,
        )
    _gc_hint(models_root)


def _changes(installed, family, draft):
    """What a start changes in a verified assembly of the target's installed
    commit: the draft, when draft, as this start resolved it, is another
    repository or commit, or the GGUF metadata, when this release derives it
    otherwise."""
    if family is None:
        return [f"no supported family is named {installed['family']}"]
    changes = []
    recorded = installed["sources"].get(layout.DRAFT)
    if draft is None:
        if recorded is not None:
            changes.append("its draft is now none")
    elif recorded is None:
        changes.append(f"its draft is now {_at(draft)}")
    elif draft.identity() != recorded:
        changes.append(
            f"{draft.name} moved from {recorded['revision'][:12]} to {draft.revision[:12]}"
            if draft.name == recorded["repo"]
            else f"its draft is now {_at(draft)}"
        )
    if installed["target_format"] == "gguf" and installed[
        "metadata"
    ] != assembly.metadata_key(installed["files"]):
        changes.append("the GGUF metadata adapter changed")
    return changes


def _resolve_draft(family, selection, installed, target):
    """The draft's repository, --draft-model or else the family's DFlash2
    release, at the commit its default branch names now: one Hub request, as
    for the target, made only when the Hub answered for the target. Else the
    installed draft stands in, unlisted, or without one a commit the Hub
    cache holds for this selection; the installed draft also stands in, with
    the reason, when the draft cannot be resolved."""
    if family.draft is None:
        # A draft-less family (Granite: n-gram predrafts).
        return None
    name = selection.draft_model or family.draft.repo
    recorded = installed and installed["sources"].get(layout.DRAFT)
    asked = _answered(target)
    if recorded and not asked:
        return hub.Repository(recorded["repo"], recorded["revision"], frozenset())
    commit = recorded["revision"] if recorded and recorded["repo"] == name else None
    try:
        return hub.Repository.resolve(
            name,
            installation=selection.link,
            installed=commit,
            unreachable=None
            if asked
            else target.unreachable_reason or "the Hub did not list the target",
        )
    except models.ModelError as error:
        if not recorded:
            if family.mtp_fallback:
                models.warn(
                    f"cannot resolve the {family.name} draft {name}; "
                    f"using the target's MTP draft when it is present: {error}"
                )
                return None
            raise
        return hub.Repository(
            recorded["repo"],
            recorded["revision"],
            frozenset(),
            unreachable_reason=str(error),
        )


def _draft(family, installed, draft):
    """The draft repository and its downloaded files, by assembly path: draft,
    as this start resolved it, when it is not the installed draft, or else
    the installed one, which is kept too when draft cannot be fetched
    (downloaded and checked)."""
    if draft is None:
        return None, {}
    recorded = installed and installed["sources"].get(layout.DRAFT)
    if draft.identity() != recorded:
        try:
            with hub.as_model_errors(f"cannot fetch the {family.name} draft"):
                return draft, _draft_files(draft, family)
        except models.ModelError as error:
            if not recorded:
                if family.mtp_fallback:
                    models.warn(
                        f"cannot use the {family.name} draft {_at(draft)}; "
                        f"using the target's MTP draft when it is present: {error}"
                    )
                    return None, {}
                raise
            models.warn(
                f"cannot use the {family.name} draft {_at(draft)}; "
                f"keeping the installed one: {error}"
            )
    repo = hub.Repository.recorded(recorded)
    return repo, _draft_files(repo, family)


def _answered(repo):
    """Whether the Hub answered for repo this start: resolve listed it, and
    not from the Hub cache in the Hub's stead."""
    return bool(repo.files) and not repo.unreachable_reason


def _at(repo):
    """repo@commit, or a local directory's path."""
    return f"{repo.name}@{repo.revision[:12]}" if repo.revision else repo.name


def _draft_files(repo, family):
    """The family's draft in repo, downloaded, by assembly path: a GGUF
    draft's single .gguf, or config.json and the safetensors weights of a
    DFlash2/DSpark checkpoint. A checkpoint configuration must state the
    family's draft signature; the runtime validates a GGUF's metadata."""
    if family.draft.format == "gguf":
        names = sorted(
            name for name in repo.files
            if name.endswith(".gguf") and "/" not in name
        )
        if len(names) != 1:
            raise models.ModelError(
                f"{repo.name} does not contain one root GGUF draft for {family.name}"
            )
        downloaded = repo.download({names[0]})
        return {layout.DRAFT + "/" + names[0]: downloaded[names[0]]}
    try:
        if "config.json" not in repo.files:
            raise models.ModelError("no config.json")
        weights = _weight_files(repo)
    except models.ModelError as error:
        raise models.ModelError(
            f"{repo.name} does not contain a DFlash2 checkpoint for {family.name}"
            f" ({error})"
        ) from error
    config = models.read_json(repo.file("config.json"))
    # The default draft's signature is checked first, then each declared
    # alternate's (Qwen3.8-27B's DSpine next to its DFlash2): the first
    # full match accepts; the default's differences name the error.
    first = None
    for candidate in family.draft.candidates:
        differences = [
            f"{key} {_config_value(config, key)!r}, not {expected!r}"
            for key, expected in candidate.signature
            if not _same(_config_value(config, key), expected)
        ]
        if first is None:
            first = differences
        if not differences:
            break
    else:
        differences = first
    if differences:
        raise models.ModelError(
            f"draft configuration is incompatible with {family.name}: "
            + "; ".join(differences)
        )
    downloaded = repo.download({"config.json", *weights})
    return {layout.DRAFT + "/" + name: path for name, path in downloaded.items()}


def _config_value(config, key):
    """config's value at a key dotted into its objects, lists as tuples, or
    None."""
    value = config
    for part in key.split("."):
        value = value.get(part) if isinstance(value, dict) else None
    return tuple(value) if isinstance(value, list) else value


def _same(value, expected):
    """JSON equality that tells booleans from numbers."""
    return value == expected and isinstance(value, bool) == isinstance(expected, bool)
