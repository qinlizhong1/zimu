from collections import deque
from enum import Enum
from typing import Any, Callable
from pydantic import BaseModel, ConfigDict


class ExecutorType(str, Enum):
    ASYNCIO = "asyncio"
    PROCESS_POOL = "process_pool"


class PipelineNode(BaseModel):
    name: str
    executor: ExecutorType
    inputs: list[str] = []
    output_key: str = ""
    handler: Callable | None = None  # async callable

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def is_dirty(self, node_versions: dict[str, int]) -> bool:
        my_version = node_versions.get(self.name, 0)
        if not self.inputs:
            return my_version == 0  # root nodes dirty until run once
        max_input = max(
            (node_versions.get(dep, 0) for dep in self.inputs), default=0
        )
        return my_version < max_input


class DAGPipeline(BaseModel):
    nodes: dict[str, PipelineNode] = {}
    edges: list[tuple[str, str]] = []

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def add_node(self, node: PipelineNode) -> None:
        self.nodes[node.name] = node

    def add_edge(self, from_node: str, to_node: str) -> None:
        self.edges.append((from_node, to_node))
        if from_node not in self.nodes[to_node].inputs:
            self.nodes[to_node].inputs.append(from_node)

    def compute_execution_plan(
        self, node_versions: dict[str, int], target: str | None = None
    ) -> list[str]:
        """Topological sort of dirty nodes reachable to target."""
        if target is None:
            all_from = {e[0] for e in self.edges}
            leaves = [n for n in self.nodes if n not in all_from]
            target = leaves[0] if leaves else list(self.nodes.keys())[-1]

        dirty_nodes = {
            name for name, node in self.nodes.items()
            if node.is_dirty(node_versions)
        }
        if not dirty_nodes:
            return []

        # Reverse BFS from target
        reverse_adj: dict[str, list[str]] = {n: [] for n in self.nodes}
        for frm, to in self.edges:
            reverse_adj[to].append(frm)

        reachable: set[str] = set()
        queue = deque([target])
        while queue:
            node = queue.popleft()
            if node in reachable:
                continue
            reachable.add(node)
            for pred in reverse_adj.get(node, []):
                queue.append(pred)

        to_execute = dirty_nodes & reachable

        # Propagate dirtiness forward: if a node is dirty, downstream
        # nodes that depend on it must also execute to consume fresh output.
        if to_execute:
            forward_adj: dict[str, list[str]] = {n: [] for n in self.nodes}
            for frm, to in self.edges:
                forward_adj[frm].append(to)

            propagated = set(to_execute)
            prop_queue = deque(to_execute)
            while prop_queue:
                node = prop_queue.popleft()
                for succ in forward_adj.get(node, []):
                    if succ in reachable and succ not in propagated:
                        propagated.add(succ)
                        prop_queue.append(succ)

            to_execute = propagated

        # Topological sort
        in_degree = {n: 0 for n in self.nodes}
        for frm, to in self.edges:
            in_degree[to] = in_degree.get(to, 0) + 1

        result = []
        q = deque([n for n in self.nodes if in_degree.get(n, 0) == 0])
        while q:
            node = q.popleft()
            if node in to_execute:
                result.append(node)
            for ds in (to for frm, to in self.edges if frm == node):
                in_degree[ds] -= 1
                if in_degree[ds] == 0:
                    q.append(ds)
        return result
