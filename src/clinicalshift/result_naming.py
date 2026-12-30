"""Parse result file names into the experiment cell they belong to."""

from dataclasses import dataclass

from clinicalshift.experiment_grid import (
    DEFAULT_EMBED_SLUG,
    DEFAULT_LLM_SLUG,
    EMBED_MODEL_SLUGS,
    EXPANDED_AUDITOR_SLUG,
    EXPANDED_RETRIEVAL_SLUG,
    LLM_MODEL_SLUGS,
    MODES,
    REGIME_COLLECTIONS,
    STRATIFIED_SLUG,
)

RESULT_PREFIX = "results_"


class UnknownResultNameError(ValueError):
    """Raised when a result file stem does not match the experiment grid."""


@dataclass(frozen=True)
class ResultCell:
    mode: str
    regime: str
    llm: str
    embedding: str
    sampling: str = "random"
    retrieval: str = "plain"

    @property
    def is_default_config(self) -> bool:
        return (
            self.llm == DEFAULT_LLM_SLUG
            and self.embedding == DEFAULT_EMBED_SLUG
            and self.sampling == "random"
            and self.retrieval == "plain"
        )

    @property
    def label(self) -> str:
        parts = [self.mode, self.regime]
        if self.embedding != DEFAULT_EMBED_SLUG:
            parts.append(self.embedding)
        if self.llm != DEFAULT_LLM_SLUG:
            parts.append(self.llm)
        if self.sampling == "stratified":
            parts.append(STRATIFIED_SLUG)
        if self.retrieval == "expanded":
            parts.append(EXPANDED_RETRIEVAL_SLUG)
        if self.retrieval == "expanded_auditor":
            parts.append(EXPANDED_AUDITOR_SLUG)
        return "_".join(parts)


def _match_prefix(text: str, candidates) -> str:
    # Longest first so "linear_audit_prompt" wins over "linear".
    for name in sorted(candidates, key=len, reverse=True):
        if text == name or text.startswith(name + "_"):
            return name
    raise UnknownResultNameError(
        f"'{text}' does not start with any of {sorted(candidates)}. "
        "Add the new name to experiment_grid.py."
    )


def parse_result_stem(stem: str) -> ResultCell:
    """Split 'results_<mode>_<regime>[_<embedding>][_<llm>]' into its parts."""
    if not stem.startswith(RESULT_PREFIX):
        raise UnknownResultNameError(f"'{stem}' does not start with '{RESULT_PREFIX}'.")
    remainder = stem[len(RESULT_PREFIX):]

    mode = _match_prefix(remainder, MODES)
    remainder = remainder[len(mode) + 1:]

    regime = _match_prefix(remainder, REGIME_COLLECTIONS)
    suffix = remainder[len(regime) + 1:]

    embedding = DEFAULT_EMBED_SLUG
    llm = DEFAULT_LLM_SLUG
    sampling = "random"
    retrieval = "plain"
    known_embeddings = set(EMBED_MODEL_SLUGS.values())
    known_llms = set(LLM_MODEL_SLUGS.values())
    for token in filter(None, suffix.split("_")):
        if token in known_embeddings:
            embedding = token
        elif token in known_llms:
            llm = token
        elif token == STRATIFIED_SLUG:
            sampling = "stratified"
        elif token == EXPANDED_RETRIEVAL_SLUG:
            retrieval = "expanded"
        elif token == EXPANDED_AUDITOR_SLUG:
            retrieval = "expanded_auditor"
        else:
            raise UnknownResultNameError(
                f"Unrecognised suffix '{token}' in '{stem}'. "
                "Add the model slug to experiment_grid.py."
            )

    return ResultCell(
        mode=mode,
        regime=regime,
        llm=llm,
        embedding=embedding,
        sampling=sampling,
        retrieval=retrieval,
    )
