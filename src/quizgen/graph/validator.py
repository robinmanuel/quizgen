"""Knowledge graph validation, normalization, and quality reporting."""

from __future__ import annotations

import networkx as nx

from quizgen.models import GraphValidationReport


def validate_graph(graph: nx.DiGraph) -> GraphValidationReport:
    """Validate and clean a NetworkX DiGraph in-place, returning a GraphValidationReport."""
    warnings: list[str] = []
    removed_empty_nodes = 0
    removed_self_loops = 0
    merged_duplicate_nodes = 0

    empty_nodes = [n for n in list(graph.nodes) if not str(n).strip()]
    for node in empty_nodes:
        graph.remove_node(node)
        removed_empty_nodes += 1

    canonical_map: dict[str, str] = {}
    for node in list(graph.nodes):
        key = str(node).strip().lower()
        if key not in canonical_map:
            canonical_map[key] = node
        else:
            target = canonical_map[key]
            if node != target:
                _merge_nodes(graph, source=node, target=target)
                merged_duplicate_nodes += 1

    self_loops = list(nx.selfloop_edges(graph))
    if self_loops:
        graph.remove_edges_from(self_loops)
        removed_self_loops = len(self_loops)

    node_count = graph.number_of_nodes()
    edge_count = graph.number_of_edges()
    components = nx.number_weakly_connected_components(graph) if node_count > 0 else 0

    if node_count == 0:
        warnings.append("Knowledge graph has no nodes.")
    if node_count > 0 and edge_count == 0:
        warnings.append("Knowledge graph has nodes but no relationships.")
    isolated = list(nx.isolates(graph))
    if isolated:
        warnings.append(f"{len(isolated)} isolated node(s) have no relationships.")

    is_valid = node_count > 0
    return GraphValidationReport(
        is_valid=is_valid,
        node_count=node_count,
        edge_count=edge_count,
        connected_components=components,
        removed_self_loops=removed_self_loops,
        removed_empty_nodes=removed_empty_nodes,
        merged_duplicate_nodes=merged_duplicate_nodes,
        warnings=warnings,
    )


def _merge_nodes(graph: nx.DiGraph, source: str, target: str) -> None:
    """Merge source node attributes and edges into target node, then remove source."""
    src_data = graph.nodes[source]
    tgt_data = graph.nodes[target]

    chunks = set(tgt_data.get("source_chunk_ids", []))
    chunks.update(src_data.get("source_chunk_ids", []))
    tgt_data["source_chunk_ids"] = sorted(chunks)
    if not tgt_data.get("description") and src_data.get("description"):
        tgt_data["description"] = src_data["description"]

    for pred, _, edata in list(graph.in_edges(source, data=True)):
        if pred != target:
            if graph.has_edge(pred, target):
                graph[pred][target]["weight"] = float(
                    graph[pred][target].get("weight", 1.0)
                ) + float(edata.get("weight", 1.0))
            else:
                graph.add_edge(pred, target, **edata)

    for _, succ, edata in list(graph.out_edges(source, data=True)):
        if succ != target:
            if graph.has_edge(target, succ):
                graph[target][succ]["weight"] = float(
                    graph[target][succ].get("weight", 1.0)
                ) + float(edata.get("weight", 1.0))
            else:
                graph.add_edge(target, succ, **edata)

    graph.remove_node(source)
