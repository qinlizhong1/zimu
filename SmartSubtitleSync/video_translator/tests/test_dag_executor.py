from video_translator.services.dag_executor import (
    DAGPipeline, PipelineNode, ExecutorType,
)


def build_linear_pipeline() -> DAGPipeline:
    p = DAGPipeline()
    for name in ["a", "b", "c", "d"]:
        p.add_node(PipelineNode(name=name, executor=ExecutorType.ASYNCIO, output_key=f"{name}_out"))
    p.add_edge("a", "b")
    p.add_edge("b", "c")
    p.add_edge("c", "d")
    return p


class TestPipelineNode:
    def test_root_node_dirty_when_never_run(self):
        node = PipelineNode(name="download", executor=ExecutorType.ASYNCIO, inputs=[])
        assert node.is_dirty({}) is True
        assert node.is_dirty({"download": 1}) is False

    def test_dirty_when_input_newer(self):
        node = PipelineNode(name="translate", executor=ExecutorType.ASYNCIO, inputs=["optimize"])
        assert node.is_dirty({"optimize": 1}) is True

    def test_clean_when_up_to_date(self):
        node = PipelineNode(name="translate", executor=ExecutorType.ASYNCIO, inputs=["optimize"])
        assert node.is_dirty({"optimize": 1, "translate": 1}) is False


class TestDAGPipeline:
    def test_linear_all_dirty(self):
        p = build_linear_pipeline()
        plan = p.compute_execution_plan({})
        assert plan == ["a", "b", "c", "d"]

    def test_linear_none_dirty(self):
        p = build_linear_pipeline()
        plan = p.compute_execution_plan({"a": 1, "b": 1, "c": 1, "d": 1})
        assert plan == []

    def test_partial_dirty(self):
        p = build_linear_pipeline()
        plan = p.compute_execution_plan({"a": 1, "b": 1, "c": 0, "d": 0})
        assert plan == ["c", "d"]

    def test_branched_dag(self):
        """a → b → c → e, a → b → d → e"""
        p = DAGPipeline()
        for name in ["a", "b", "c", "d", "e"]:
            p.add_node(PipelineNode(name=name, executor=ExecutorType.ASYNCIO))
        p.add_edge("a", "b")
        p.add_edge("b", "c")
        p.add_edge("b", "d")
        p.add_edge("c", "e")
        p.add_edge("d", "e")

        # Only c is dirty → c and e should execute
        plan = p.compute_execution_plan({"a": 1, "b": 1, "c": 0, "d": 1, "e": 0})
        assert "c" in plan
        assert "e" in plan
        assert "a" not in plan
        assert "d" not in plan
