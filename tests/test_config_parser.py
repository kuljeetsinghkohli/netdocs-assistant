"""Tests for the device config parser's chunk prefix (golden Q24 fix)."""

from __future__ import annotations

from pathlib import Path

from netdocs.ingestion.parsers.config_parser import parse_config
from netdocs.retriever.bm25_index import BM25Index

_CONFIGS = Path(__file__).resolve().parent.parent / "data" / "raw" / "configs"


def _chunks(name: str):
    return parse_config(_CONFIGS / name)


class TestConfigChunkPrefix:
    def test_every_chunk_has_doc_type_source_and_site(self):
        for chunk in _chunks("LON-DC01-RTR01.cfg"):
            first_line = chunk.text.splitlines()[0]
            assert first_line.startswith("[DOC_TYPE: config] [SOURCE: LON-DC01-RTR01]")
            assert "[SITE: LON-DC01]" in first_line

    def test_bgp_block_is_labelled(self):
        bgp = [c for c in _chunks("LON-DC01-RTR01.cfg")
               if c.metadata["block_type"] == "router_bgp"]
        assert len(bgp) == 1
        text = bgp[0].text
        assert "[BLOCK: router bgp 65001]" in text
        assert "BGP routing configuration" in text
        # The original config lines are kept after the prefix.
        assert "router bgp 65001" in text.splitlines()[2:]

    def test_metadata_unchanged(self):
        bgp = next(c for c in _chunks("LON-DC01-RTR01.cfg")
                   if c.metadata["block_type"] == "router_bgp")
        assert bgp.metadata["hostname"] == "LON-DC01-RTR01"
        assert bgp.metadata["site_id"] == "LON-DC01"
        assert bgp.metadata["block_name"] == "65001"

    def test_vedge_config_is_prefixed(self):
        for chunk in _chunks("LON-BR01-VE01.cfg"):
            assert chunk.text.startswith("[DOC_TYPE: config] [SOURCE: LON-BR01-VE01]")

    def test_comment_header_moves_to_following_block(self):
        bgp = next(c for c in _chunks("AWS-USE1-COR.cfg")
                   if c.metadata["block_type"] == "router_bgp")
        assert "! --- BGP for AWS TGW ---" in bgp.text
        sdwan = next(c for c in _chunks("AWS-USE1-COR.cfg")
                     if c.metadata["block_type"] == "sdwan")
        assert "BGP for AWS TGW" not in sdwan.text

    def test_bm25_ranks_lon_dc01_router_first(self):
        """Q24: 'What BGP configuration is on the LON-DC01 router?'

        The eval scores by source file, so the top keyword hit must come
        from LON-DC01-RTR01 (the cross-encoder then picks the BGP block).
        """
        chunks = []
        for cfg in sorted(_CONFIGS.glob("*.cfg")):
            chunks.extend(parse_config(cfg))
        index = BM25Index(
            ids=[c.doc_id for c in chunks],
            corpus=[c.text for c in chunks],
        )
        results = index.query(
            "What BGP configuration is on the LON-DC01 router?", n_results=5
        )
        by_id = {c.doc_id: c for c in chunks}
        top = by_id[results[0]["id"]]
        assert top.metadata["hostname"] == "LON-DC01-RTR01"


class TestBM25Stopwords:
    def test_stopwords_dropped(self):
        from netdocs.retriever.bm25_index import _tokenise

        assert _tokenise("What BGP configuration is on the LON-DC01 router?") == [
            "bgp", "configuration", "lon", "dc01", "router",
        ]
