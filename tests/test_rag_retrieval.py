import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from rag.knowledeg_base_manager import KnowledgeBaseManager
from rag.embedding_provider import (LocalEmbeddings, embed_query_with_fallback, get_embeddings,
                                    resolve_embedding_base_url)


class EmbeddingEndpointTests(unittest.TestCase):
    def test_alibaba_workspace_legacy_path_uses_embedding_endpoint(self):
        with patch.dict('os.environ', {'EMBEDDING_BASE_URL': 'https://ws-test.cn-beijing.maas.aliyuncs.com/api/v1/'}):
            self.assertEqual(resolve_embedding_base_url('openai_compatible'),
                             'https://ws-test.cn-beijing.maas.aliyuncs.com/compatible-mode/v1')

    def test_other_compatible_endpoint_path_is_preserved(self):
        url = 'https://example.invalid/api/v1'
        with patch.dict('os.environ', {'EMBEDDING_BASE_URL': url}):
            self.assertEqual(resolve_embedding_base_url('openai_compatible'), url)

    def test_ollama_does_not_use_a_configured_cloud_key(self):
        with patch.dict('os.environ', {'EMBEDDING_PROVIDER': 'ollama',
                        'EMBEDDING_API_KEY': 'cloud-key', 'DASHSCOPE_API_KEY': 'legacy-key'}, clear=True):
            with patch('langchain_openai.OpenAIEmbeddings') as embeddings:
                get_embeddings()
        self.assertEqual(embeddings.call_args.kwargs['api_key'], 'ollama')


class SparseFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_local_documents_and_query_use_their_own_embedding_modes(self):
        class Vector:
            def tolist(self):
                return [0.4, 0.6]

        with patch('rag.embedding_provider._load_fastembed') as load:
            model = load.return_value
            model.passage_embed.return_value = iter([Vector()])
            model.query_embed.return_value = iter([Vector()])
            local = LocalEmbeddings('local-model')
            self.assertEqual(await local.aembed_documents(['source']), [[0.4, 0.6]])
            self.assertEqual(await local.aembed_query('question'), [0.4, 0.6])
            model.passage_embed.assert_called_once_with(['source'])
            model.query_embed.assert_called_once_with('question')

    async def test_permanent_provider_rejection_does_not_retry(self):
        error = RuntimeError("provider rejected request")
        error.status_code = 400
        error.code = "Arrearage"
        embeddings = AsyncMock()
        embeddings.aembed_query.side_effect = error
        self.assertEqual(await embed_query_with_fallback(embeddings, "refund"), [])
        embeddings.aembed_query.assert_awaited_once_with("refund")

    async def test_transient_provider_failure_retries(self):
        error = RuntimeError("provider response timed out")
        error.status_code = 504
        embeddings = AsyncMock()
        embeddings.aembed_query.side_effect = [error, [0.1, 0.2]]
        with patch("rag.embedding_provider.asyncio.sleep", new_callable=AsyncMock):
            result = await embed_query_with_fallback(embeddings, "refund")
        self.assertEqual(result, [0.1, 0.2])
        self.assertEqual(embeddings.aembed_query.await_count, 2)

    async def test_hybrid_search_keeps_best_rank_when_deduplicating_parents(self):
        client = AsyncMock()
        client.hybrid_search.return_value = [[
            {"entity": {"parent_id": "important"}}, {"entity": {"parent_id": "other"}},
            {"entity": {"parent_id": "important"}}, {"entity": {}},
        ]]
        manager = KnowledgeBaseManager(client, embeddings=None, collection_name="kb", dense_dim=3)
        manager.get_dense_vector = AsyncMock(return_value=[0.1, 0.2, 0.3])
        self.assertEqual(await manager.hybrid_retrieval_knowledge_base("refund", "kb-1", 5),
                         ["important", "other"])

    async def test_embedding_failure_uses_bm25_and_deduplicates_parent_ids(self):
        client = AsyncMock()
        client.search.return_value = [[
            {"entity": {"parent_id": "parent-a"}},
            {"entity": {"parent_id": "parent-a"}},
            {"entity": {"parent_id": "parent-b"}},
        ]]
        manager = KnowledgeBaseManager(client, embeddings=None, collection_name="kb", dense_dim=3)
        manager.get_dense_vector = AsyncMock(return_value=[])

        with patch("rag.knowledeg_base_manager.get_stream_writer", return_value=lambda _: None):
            parent_ids = await manager.hybrid_retrieval_knowledge_base("refund policy", "kb-1", 5)

        self.assertEqual(parent_ids, ["parent-a", "parent-b"])
        self.assertEqual(client.search.await_args.kwargs["anns_field"], "sparse_bm25")
        self.assertEqual(client.search.await_args.kwargs["search_params"]["metric_type"], "BM25")
        self.assertIn('user_id == 5', client.search.await_args.kwargs["filter"])

    async def test_returns_empty_when_both_embedding_and_sparse_search_fail(self):
        client = AsyncMock()
        client.search.side_effect = RuntimeError("Milvus unavailable")
        manager = KnowledgeBaseManager(client, embeddings=None, collection_name="kb", dense_dim=3)
        manager.get_dense_vector = AsyncMock(return_value=[])

        with patch("rag.knowledeg_base_manager.get_stream_writer", return_value=lambda _: None):
            parent_ids = await manager.hybrid_retrieval_knowledge_base("refund policy", "kb-1", 5)

        self.assertEqual(parent_ids, [])


if __name__ == "__main__":
    unittest.main()
