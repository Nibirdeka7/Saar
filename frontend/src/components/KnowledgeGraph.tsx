"use client";

import React, { useMemo } from "react";
import {
  ReactFlow,
  Background,
  Controls,
  MiniMap,
  Node,
  Edge,
  Position,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import dagre from "dagre";

interface RawNode {
  id: string;
  label: string;
  type: string;
}

interface RawEdge {
  id?: string;
  source: string;
  target: string;
  label: string;
}

interface Props {
  nodes: RawNode[];
  edges: RawEdge[];
}

function layoutGraph(rawNodes: RawNode[], rawEdges: RawEdge[]): { nodes: Node[]; edges: Edge[] } {
  const g = new dagre.graphlib.Graph();
  g.setDefaultEdgeLabel(() => ({}));
  g.setGraph({ rankdir: "LR", nodesep: 45, ranksep: 90 });

  for (const n of rawNodes) {
    g.setNode(n.id, { width: 180, height: 52 });
  }
  for (const e of rawEdges) {
    if (g.hasNode(e.source) && g.hasNode(e.target)) {
      g.setEdge(e.source, e.target);
    }
  }

  dagre.layout(g);

  const nodes: Node[] = rawNodes.map((n) => {
    const pos = g.node(n.id) || { x: 0, y: 0 };
    return {
      id: n.id,
      position: { x: pos.x - 90, y: pos.y - 26 },
      sourcePosition: Position.Right,
      targetPosition: Position.Left,
      data: {
        label: (
          <div className="text-left">
            <div className="text-[10px] font-semibold uppercase tracking-wider text-blue-600">
              {n.type}
            </div>
            <div className="text-xs font-semibold text-slate-900 truncate max-w-[150px]">
              {n.label}
            </div>
          </div>
        ),
      },
      style: {
        background: "#ffffff",
        border: "1px solid #cbd5e1",
        borderRadius: "10px",
        padding: "8px 12px",
        width: 180,
        boxShadow: "0 1px 3px rgba(15, 23, 42, 0.08)",
      },
    };
  });

  const edges: Edge[] = rawEdges.map((e, idx) => ({
    id: e.id || `${e.source}-${e.target}-${idx}`,
    source: e.source,
    target: e.target,
    label: e.label,
    animated: true,
    style: { stroke: "#64748b" },
    labelStyle: { fontSize: 10, fill: "#475569", fontWeight: 600 },
  }));

  return { nodes, edges };
}

export default function KnowledgeGraph({ nodes, edges }: Props) {
  const layout = useMemo(() => layoutGraph(nodes, edges), [nodes, edges]);

  if (!nodes.length) {
    return (
      <div className="flex h-[420px] items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50 text-sm text-slate-500">
        No Knowledge Graph entities indexed in this project yet. Upload a document to extract entities and relationships.
      </div>
    );
  }

  return (
    <div className="h-[520px] w-full rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden">
      <ReactFlow nodes={layout.nodes} edges={layout.edges} fitView>
        <Background gap={16} color="#e2e8f0" />
        <Controls />
        <MiniMap nodeColor="#3b82f6" />
      </ReactFlow>
    </div>
  );
}
