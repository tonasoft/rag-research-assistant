def test_add_and_query_round_trip(vector_store):
    vector_store.add_document_chunks("doc.txt", ["The sky is blue.", "Bananas are yellow."])
    results = vector_store.query("anything", top_k=2)

    assert len(results) == 2
    assert {r.text for r in results} == {"The sky is blue.", "Bananas are yellow."}
    assert all(r.source == "doc.txt" for r in results)
    assert {r.chunk_index for r in results} == {0, 1}


def test_query_on_empty_store_returns_no_results(vector_store):
    assert vector_store.query("anything") == []


def test_add_document_chunks_with_no_chunks_is_noop(vector_store):
    assert vector_store.add_document_chunks("empty.txt", []) == 0
    assert vector_store.document_count() == 0


def test_document_count_and_list_sources(vector_store):
    vector_store.add_document_chunks("a.txt", ["chunk one"])
    vector_store.add_document_chunks("b.txt", ["chunk two", "chunk three"])

    assert vector_store.document_count() == 3
    assert vector_store.list_sources() == ["a.txt", "b.txt"]


def test_query_top_k_is_capped_to_available_documents(vector_store):
    vector_store.add_document_chunks("a.txt", ["only chunk"])
    results = vector_store.query("anything", top_k=10)
    assert len(results) == 1
