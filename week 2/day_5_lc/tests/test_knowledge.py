from tools.knowledge import search_knowledge


def test_search_knowledge_finds_react():
    result = search_knowledge.invoke({
        "query": "ReAct reasoning acting"
    })

    assert "ReAct" in result


def test_search_knowledge_finds_fastapi():
    result = search_knowledge.invoke({
        "query": "FastAPI Python API"
    })

    assert "FastAPI" in result