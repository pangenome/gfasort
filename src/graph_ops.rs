use crate::graph::{BiEdge, BiNode, BiPath, Handle};
use crate::legacy_graph_ops::{Edge, Graph, Node};
use std::collections::{BTreeSet, BinaryHeap};
use crate::{HashMap, HashSet};
use std::cmp::Reverse;
use sha2::{Sha256, Digest};

/// A bidirected graph that extends the basic Graph with orientation support
/// Uses Vec for nodes (indexed by node ID) for stable iteration order like ODGI
#[derive(Clone)]
pub struct BidirectedGraph {
    pub nodes: Vec<Option<BiNode>>,  // Index = node ID, stable iteration order
    pub edges: HashSet<BiEdge>,
    pub paths: Vec<BiPath>,
    /// Order in which nodes were added (preserves GFA file order for SGD seeding)
    pub node_order: Vec<usize>,
}

impl std::fmt::Debug for BidirectedGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BidirectedGraph")
            .field("node_count", &self.node_count())
            .field("edge_count", &self.edges.len())
            .field("path_count", &self.paths.len())
            .finish()
    }
}

impl Default for BidirectedGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl BidirectedGraph {
    /// Apply a node ID remapping to renumber nodes in the graph
    pub fn apply_node_id_mapping(&mut self, mapping: &HashMap<usize, usize>) {
        // Create new nodes vec with remapped IDs
        let max_new_id = mapping.values().max().copied().unwrap_or(0);
        let mut new_nodes = vec![None; max_new_id + 1];

        for (old_id, node_opt) in self.nodes.iter().enumerate() {
            if let Some(node) = node_opt {
                let new_id = mapping.get(&old_id).copied().unwrap_or(old_id);
                let mut new_node = node.clone();
                new_node.id = new_id;
                new_nodes[new_id] = Some(new_node);
            }
        }
        self.nodes = new_nodes;

        // Update edges with new node IDs
        let mut new_edges = HashSet::default();
        for edge in &self.edges {
            let new_from_id = mapping.get(&edge.from.node_id()).copied().unwrap_or(edge.from.node_id());
            let new_to_id = mapping.get(&edge.to.node_id()).copied().unwrap_or(edge.to.node_id());

            let new_from = if edge.from.is_reverse() {
                Handle::reverse(new_from_id)
            } else {
                Handle::forward(new_from_id)
            };

            let new_to = if edge.to.is_reverse() {
                Handle::reverse(new_to_id)
            } else {
                Handle::forward(new_to_id)
            };

            new_edges.insert(BiEdge::new(new_from, new_to));
        }
        self.edges = new_edges;

        // Update paths with new node IDs
        for path in &mut self.paths {
            for handle in &mut path.steps {
                let new_id = mapping.get(&handle.node_id()).copied().unwrap_or(handle.node_id());
                *handle = if handle.is_reverse() {
                    Handle::reverse(new_id)
                } else {
                    Handle::forward(new_id)
                };
            }
        }
    }

    /// Compact the graph by merging linear chains of nodes
    /// Renumber nodes to be sequential starting from 1
    pub fn renumber_nodes_sequentially(&mut self) {
        let mut old_to_new: HashMap<usize, usize> = HashMap::default();
        let mut new_id = 1;

        // Create mapping from old to new IDs
        for (old_id, node_opt) in self.nodes.iter().enumerate() {
            if node_opt.is_some() {
                old_to_new.insert(old_id, new_id);
                new_id += 1;
            }
        }

        // Apply the renumbering
        self.apply_node_id_mapping(&old_to_new);
    }

    pub fn compact(&mut self) {
        let mut compacted = true;

        // Keep compacting until no more changes
        while compacted {
            compacted = false;

            // Find simple components (linear chains)
            let components = self.find_simple_components();

            // Merge each component, indexing paths and edges once per round
            let mut index = CompactionIndex::new(self);
            for component in components {
                if component.len() >= 2 && self.merge_component_v2(&component, &mut index) {
                    compacted = true;
                }
            }
            index.write_paths(&mut self.paths);

            if !compacted {
                break;
            }
        }
    }

    /// Find simple components (linear chains that can be merged)
    fn find_simple_components(&self) -> Vec<Vec<Handle>> {
        let mut components = Vec::new();
        let mut visited = crate::HashSet::default();
        let mut merged_nodes = crate::HashSet::default();

        // Build adjacency lists
        let mut forward_edges: crate::HashMap<Handle, Vec<Handle>> =
            crate::HashMap::default();
        let mut backward_edges: crate::HashMap<Handle, Vec<Handle>> =
            crate::HashMap::default();

        for edge in &self.edges {
            forward_edges.entry(edge.from).or_default().push(edge.to);
            backward_edges.entry(edge.to).or_default().push(edge.from);

            // Also consider the implied reverse edge
            forward_edges
                .entry(edge.to.flip())
                .or_default()
                .push(edge.from.flip());
            backward_edges
                .entry(edge.from.flip())
                .or_default()
                .push(edge.to.flip());
        }

        // For every handle visited by a path, the step that follows it:
        // Some(next) if every visit is followed by the same handle, None if
        // a visit ends a path or visits are followed by different handles.
        let mut path_next: crate::HashMap<Handle, Option<Handle>> = crate::HashMap::default();
        for path in &self.paths {
            for (i, &step) in path.steps.iter().enumerate() {
                let next = path.steps.get(i + 1).copied();
                path_next
                    .entry(step)
                    .and_modify(|seen| {
                        if *seen != next {
                            *seen = None;
                        }
                    })
                    .or_insert(next);
            }
        }

        // Two handles are perfect neighbors (can be merged) if every path visit
        // of `from` continues to `to`, and every visit of to' continues to from'
        // (bidirected consistency)
        let are_perfect_neighbors = |from: Handle, to: Handle| -> bool {
            path_next.get(&from).is_none_or(|next| *next == Some(to))
                && path_next.get(&to.flip()).is_none_or(|next| *next == Some(from.flip()))
        };

        // Find linear chains
        for handle in self
            .nodes
            .iter()
            .enumerate()
            .filter_map(|(id, n)| if n.is_some() { Some(id) } else { None })
            .flat_map(|id| vec![Handle::forward(id), Handle::reverse(id)])
        {
            if visited.contains(&handle) {
                continue;
            }

            // Walk back to the first handle of the chain. Starting in the
            // middle merged only the part after `handle` per round, so a chain
            // whose node ids decrease along it took one round per node.
            let first = handle;
            let mut handle = handle;
            while let Some(&[prev]) = backward_edges.get(&handle).map(|v| v.as_slice()) {
                if prev == first
                    || visited.contains(&prev)
                    || forward_edges.get(&prev).map(|v| v.len()) != Some(1)
                    || !are_perfect_neighbors(prev, handle)
                {
                    break;
                }
                handle = prev;
            }

            // Check if this could be the start of a chain
            let out_degree = forward_edges.get(&handle).map(|v| v.len()).unwrap_or(0);

            if out_degree == 1 {
                // Try to extend a chain from here
                let mut chain = vec![handle];
                visited.insert(handle);

                let mut current = handle;
                while let Some(nexts) = forward_edges.get(&current) {
                    if nexts.len() != 1 {
                        break;
                    }

                    let next = nexts[0];
                    let next_in_degree = backward_edges.get(&next).map(|v| v.len()).unwrap_or(0);

                    if next_in_degree != 1 || visited.contains(&next) {
                        break;
                    }

                    // Check if they are perfect neighbors
                    if !are_perfect_neighbors(current, next) {
                        break;
                    }

                    chain.push(next);
                    visited.insert(next);
                    current = next;

                    // Check next's out degree
                    let next_out_degree = forward_edges.get(&next).map(|v| v.len()).unwrap_or(0);
                    if next_out_degree != 1 {
                        break;
                    }
                }

                if chain.len() >= 2 {
                    // Check if any node in this chain has already been merged
                    let mut already_merged = false;
                    for &h in &chain {
                        if merged_nodes.contains(&h.node_id()) {
                            already_merged = true;
                            break;
                        }
                    }

                    if !already_merged {
                        // Mark all nodes in this chain as merged
                        for &h in &chain {
                            merged_nodes.insert(h.node_id());
                        }
                        components.push(chain);
                    }
                }
            }
        }

        components
    }
    
    /// Merge a component (chain of handles) into a single node - Version 2
    /// Returns true if the merge was successful.
    ///
    /// Paths are read and rewritten through `index`, and only on the steps
    /// that visit the chain's nodes; `compact` writes them back after the
    /// round. Only the edges touching the chain are replaced.
    fn merge_component_v2(&mut self, handles: &[Handle], index: &mut CompactionIndex) -> bool {
        if handles.len() < 2 {
            return false;
        }

        // First, build a complete mapping of what needs to be replaced
        // This includes both the handles in the chain and their flipped versions:
        // each handle maps to its position in the forward chain, each flipped
        // handle to its position in the reverse chain
        let mut handle_mapping = crate::HashMap::default();
        
        // Create new sequence by concatenating
        let mut new_sequence = Vec::new();
        for &handle in handles {
            if let Some(node) = self.nodes.get(handle.node_id()).and_then(|n| n.as_ref()) {
                if handle.is_reverse() {
                    new_sequence.extend(crate::graph::reverse_complement(&node.sequence));
                } else {
                    new_sequence.extend(&node.sequence);
                }
            }
        }
        
        // Create new node
        let new_node_id = self.next_node_id();
        let new_handle_forward = Handle::forward(new_node_id);
        let new_handle_reverse = Handle::reverse(new_node_id);
        
        for (i, &handle) in handles.iter().enumerate() {
            handle_mapping.insert(handle, i);
            handle_mapping.insert(handle.flip(), handles.len() - 1 - i);
        }
        let rev_chain: Vec<Handle> = handles.iter().rev().map(|h| h.flip()).collect();
        let merged_node_ids: crate::HashSet<usize> =
            handles.iter().map(|h| h.node_id()).collect();

        // Steps on the chain's nodes, in path order. A forward chain starts
        // at handles[0] and a reverse one at rev_chain[0], both on the chain,
        // so no other step can be part of a chain occurrence.
        let occurrences = index.steps_on(&merged_node_ids);

        // Validate that paths can be properly updated: every step on the
        // chain must lie in a complete forward or reverse chain occurrence
        let mut covered = crate::HashSet::default();
        for &(path, step) in &occurrences {
            if covered.contains(&(path, step)) {
                continue;
            }
            let handle = index.handle(path, step);
            let forward = if handle_mapping[&handle] == 0 {
                index.match_chain(path, step, handles)
            } else {
                None
            };
            let found = forward.or_else(|| {
                if handle == rev_chain[0] {
                    index.match_chain(path, step, &rev_chain)
                } else {
                    None
                }
            });
            match found {
                Some(steps) => covered.extend(steps.into_iter().map(|s| (path, s))),
                // The handle appears but not as part of a complete chain:
                // cannot compact this chain
                None => return false,
            }
        }
        
        // All paths validated - proceed with the merge
        self.add_node(new_node_id, new_sequence);

        // Update all paths: replace each forward or reverse chain occurrence
        // by the new node, scanning like a left-to-right pass over the path
        let mut replaced = crate::HashSet::default();
        for &(path, step) in &occurrences {
            if replaced.contains(&(path, step)) {
                continue;
            }
            for (chain, new_handle) in [
                (handles, new_handle_forward),
                (rev_chain.as_slice(), new_handle_reverse),
            ] {
                if let Some(steps) = index.match_chain(path, step, chain) {
                    replaced.extend(steps.iter().map(|&s| (path, s)));
                    index.replace(path, &steps, new_handle);
                    break;
                }
            }
        }
        
        // Update edges
        let first_handle = handles[0];
        let last_handle = handles[handles.len() - 1];

        // Edges touching the chain; all others are kept as they are
        let mut touched: Vec<BiEdge> = index
            .edges_on(&merged_node_ids)
            .into_iter()
            .filter(|edge| self.edges.contains(edge))
            .collect();
        touched.sort_unstable();
        touched.dedup();

        let mut new_edges = Vec::new();
        for edge in &touched {
            self.edges.remove(edge);
            let from_in_chain = merged_node_ids.contains(&edge.from.node_id());
            let to_in_chain = merged_node_ids.contains(&edge.to.node_id());

            if from_in_chain && to_in_chain {
                // Both ends are in the chain - this is an internal edge, skip it
                continue;
            } else if from_in_chain {
                // Edge goes FROM a node in the chain TO outside
                // Check if it's from the last handle of the forward chain
                if edge.from == last_handle {
                    new_edges.push(BiEdge {
                        from: new_handle_forward,
                        to: edge.to,
                    });
                }
                // Check if it's from the first handle of the reverse chain
                if edge.from == first_handle.flip() {
                    new_edges.push(BiEdge {
                        from: new_handle_reverse,
                        to: edge.to,
                    });
                }
            } else {
                // Edge goes FROM outside TO a node in the chain
                // Check if it's to the first handle of the forward chain
                if edge.to == first_handle {
                    new_edges.push(BiEdge {
                        from: edge.from,
                        to: new_handle_forward,
                    });
                }
                // Check if it's to the last handle of the reverse chain
                if edge.to == last_handle.flip() {
                    new_edges.push(BiEdge {
                        from: edge.from,
                        to: new_handle_reverse,
                    });
                }
            }
        }
        for edge in new_edges {
            if self.edges.insert(edge) {
                index.add_edge(edge);
            }
        }

        // Remove old nodes (set to None in Vec)
        for &handle in handles {
            let node_id = handle.node_id();
            if node_id < self.nodes.len() {
                self.nodes[node_id] = None;
            }
        }

        true
    }

    fn next_node_id(&self) -> usize {
        self.nodes.len()
    }
    pub fn new() -> Self {
        BidirectedGraph {
            nodes: Vec::new(),
            edges: HashSet::default(),
            paths: Vec::new(),
            node_order: Vec::new(),
        }
    }

    /// Get the paths that pass through a given node
    pub fn paths_through_node(&self, node_id: usize) -> Vec<usize> {
        let mut paths_with_node = Vec::new();
        for (path_idx, path) in self.paths.iter().enumerate() {
            for handle in &path.steps {
                if handle.node_id() == node_id {
                    paths_with_node.push(path_idx);
                    break;  // Only need to add each path once
                }
            }
        }
        paths_with_node
    }

    /// Get total sequence length in the graph
    pub fn total_sequence_length(&self) -> usize {
        self.nodes.iter()
            .filter_map(|n| n.as_ref())
            .map(|node| node.sequence.len())
            .sum()
    }

    /// Get the number of nodes in the graph
    pub fn node_count(&self) -> usize {
        self.nodes.iter().filter(|n| n.is_some()).count()
    }

    /// Convert from the old Graph format to BidirectedGraph
    pub fn from_graph(graph: Graph) -> Self {
        let mut bi_graph = BidirectedGraph::new();

        // Convert nodes
        for (id, node) in graph.nodes {
            let bi_node = BiNode {
                id,
                sequence: node.sequence,
                rank: Some(node.rank as u64),
            };
            bi_graph.add_node(id, bi_node.sequence);
        }

        // Convert edges (all as forward-to-forward for now)
        for edge in graph.edges {
            let bi_edge = BiEdge::new(Handle::forward(edge.from), Handle::forward(edge.to));
            bi_graph.edges.insert(bi_edge);
        }

        // Convert paths (all as forward steps for now)
        for (name, path) in graph.paths {
            let mut bi_path = BiPath::new(name);
            for node_id in path {
                bi_path.add_step(Handle::forward(node_id));
            }
            bi_graph.paths.push(bi_path);
        }

        bi_graph
    }

    /// Convert back to the old Graph format for compatibility
    pub fn to_graph(&self) -> Graph {
        let mut graph = Graph::new();

        // Convert nodes
        for (id, node_opt) in self.nodes.iter().enumerate() {
            if let Some(bi_node) = node_opt {
                let node = Node {
                    id,
                    sequence: bi_node.sequence.clone(),
                    rank: bi_node.rank.unwrap_or(0) as f64,
                };
                graph.nodes.insert(id, node);
            }
        }

        // Convert edges - for now we only include forward-to-forward edges
        // This is a limitation but maintains compatibility
        for bi_edge in &self.edges {
            if !bi_edge.from.is_reverse() && !bi_edge.to.is_reverse() {
                let edge = Edge {
                    from: bi_edge.from.node_id(),
                    to: bi_edge.to.node_id(),
                };
                graph.edges.insert(edge);
            }
        }

        // Convert paths - extracting just node IDs
        for bi_path in &self.paths {
            let path_nodes: Vec<usize> = bi_path
                .steps
                .iter()
                .map(|handle| handle.node_id())
                .collect();
            graph.paths.push((bi_path.name.clone(), path_nodes));
        }

        graph
    }

    /// Add a node to the graph
    pub fn add_node(&mut self, id: usize, sequence: Vec<u8>) {
        // Resize vector if needed to accommodate this ID
        if id >= self.nodes.len() {
            self.nodes.resize(id + 1, None);
        }
        // Only add to node_order if this is a new node (not overwriting)
        if self.nodes[id].is_none() {
            self.node_order.push(id);
        }
        self.nodes[id] = Some(BiNode::new(id, sequence));
    }

    /// Add an edge to the graph
    pub fn add_edge(&mut self, from: Handle, to: Handle) {
        let edge = BiEdge::new(from, to);

        // Check if the complement edge already exists
        // The complement of A+ -> B+ is B- -> A-
        let complement = BiEdge::new(to.flip(), from.flip());

        // Only add the edge if neither it nor its complement is already present
        if !self.edges.contains(&edge) && !self.edges.contains(&complement) {
            // Add the edge as-is (not in canonical form which might flip node IDs incorrectly)
            self.edges.insert(edge);
        }
    }

    /// Get sequence for a handle (forward or reverse complement)
    pub fn get_sequence(&self, handle: Handle) -> Option<Vec<u8>> {
        self.nodes
            .get(handle.node_id())
            .and_then(|n| n.as_ref())
            .map(|node| node.get_sequence(handle.is_reverse()))
    }

    /// Check if an edge exists (checking both the edge and its complement)
    pub fn has_edge(&self, from: Handle, to: Handle) -> bool {
        let edge = BiEdge::new(from, to);
        let complement = BiEdge::new(to.flip(), from.flip());
        self.edges.contains(&edge) || self.edges.contains(&complement)
    }

    /// Get all edges from a handle
    pub fn edges_from(&self, handle: Handle) -> Vec<Handle> {
        let mut result = Vec::new();
        for edge in &self.edges {
            if edge.from == handle {
                result.push(edge.to);
            } else if edge.to.flip() == handle {
                // This edge's complement has handle as from
                result.push(edge.from.flip());
            }
        }
        result
    }

    /// Get all edges to a handle
    pub fn edges_to(&self, handle: Handle) -> Vec<Handle> {
        let mut result = Vec::new();
        for edge in &self.edges {
            if edge.to == handle {
                result.push(edge.from);
            } else if edge.from.flip() == handle {
                // This edge's complement has handle as to
                result.push(edge.to.flip());
            }
        }
        result
    }

    /// Build a path from a sequence of node IDs with orientations
    pub fn build_path(&mut self, name: String, steps: Vec<(usize, bool)>) {
        let mut path = BiPath::new(name);
        for (node_id, is_reverse) in steps {
            path.add_step(Handle::new(node_id, is_reverse));
        }
        self.paths.push(path);
    }

    /// Write graph in GFA format with proper orientations
    pub fn write_gfa<W: std::io::Write>(&self, writer: &mut W) -> std::io::Result<()> {
        // Write header
        writeln!(writer, "H\tVN:Z:1.0")?;

        // Write segments (nodes)
        for (node_id, node_opt) in self.nodes.iter().enumerate() {
            if let Some(node) = node_opt {
                let seq_str = String::from_utf8_lossy(&node.sequence);
                writeln!(writer, "S\t{}\t{}", node_id, seq_str)?;
            }
        }

        // Write links (edges) with orientations
        // NOTE: We do NOT canonicalize edges when writing!
        // If we have edge A+ -> B+, its reverse complement is B- -> A-
        // If we canonicalize 3+ -> 2+ to 2- -> 3-, and we already have 2+ -> 3+,
        // the output will incorrectly show both 2+ -> 3+ and 2- -> 3-, which
        // violates the bidirected graph property.
        for edge in &self.edges {
            writeln!(
                writer,
                "L\t{}\t{}\t{}\t{}\t0M",
                edge.from.node_id(),
                edge.from.orientation_char(),
                edge.to.node_id(),
                edge.to.orientation_char()
            )?;
        }

        // Write paths with orientations
        for path in &self.paths {
            write!(writer, "P\t{}\t", path.name)?;

            // Write path steps with orientations
            let steps: Vec<String> = path
                .steps
                .iter()
                .map(|handle| format!("{}{}", handle.node_id(), handle.orientation_char()))
                .collect();
            write!(writer, "{}\t*", steps.join(","))?;

            writeln!(writer)?;
        }

        Ok(())
    }
    
    /// Validate graph consistency - check that all edges reference existing nodes and paths are valid
    pub fn validate_graph_consistency(&self, phase: &str) -> bool {
        let mut errors = Vec::new();

        // Check all edges reference existing nodes
        for edge in &self.edges {
            let from_id = edge.from.node_id();
            let to_id = edge.to.node_id();
            if from_id >= self.nodes.len() || self.nodes[from_id].is_none() {
                errors.push(format!("Edge references non-existent node: {} (from)", from_id));
            }
            if to_id >= self.nodes.len() || self.nodes[to_id].is_none() {
                errors.push(format!("Edge references non-existent node: {} (to)", to_id));
            }
        }

        // Check all path steps reference existing nodes
        for path in &self.paths {
            for handle in &path.steps {
                let node_id = handle.node_id();
                if node_id >= self.nodes.len() || self.nodes[node_id].is_none() {
                    errors.push(format!("Path {} references non-existent node: {}", path.name, node_id));
                }
            }
        }

        if !errors.is_empty() {
            eprintln!("\n[ERROR] Graph validation failed at phase: {}", phase);
            for error in errors.iter().take(10) {
                eprintln!("  {}", error);
            }
            if errors.len() > 10 {
                eprintln!("  ... and {} more errors", errors.len() - 10);
            }
            false
        } else {
            true
        }
    }

    /// Compute SHA-256 hash of a path's sequence
    pub fn compute_path_hash(&self, path: &BiPath) -> String {
        let mut hasher = Sha256::new();

        for handle in &path.steps {
            if let Some(seq) = self.get_sequence(*handle) {
                hasher.update(&seq);
            }
        }

        format!("{:x}", hasher.finalize())
    }

    /// Compute SHA-256 hashes for all paths
    pub fn compute_all_path_hashes(&self) -> HashMap<String, String> {
        let mut hashes = HashMap::default();
        for path in &self.paths {
            hashes.insert(path.name.clone(), self.compute_path_hash(path));
        }
        hashes
    }

    /// Validate paths - check basic statistics and optionally verify hashes haven't changed
    /// NOTE: Repeated consecutive nodes ARE VALID in seqwish/odgi graphs!
    /// They represent structural variation (indels, duplications, etc.)
    pub fn validate_paths(&self, _phase: &str) -> bool {
        // Compute and display path hashes
        let _hashes = self.compute_all_path_hashes();

        // Just print statistics for now - repeated nodes are actually valid!
        let mut has_repeats = false;
        for path in &self.paths {
            let mut node_counts = HashMap::default();
            let mut consecutive_repeats = 0;

            for handle in &path.steps {
                *node_counts.entry(handle.node_id()).or_insert(0) += 1;
            }

            for i in 0..(path.steps.len().saturating_sub(1)) {
                if path.steps[i] == path.steps[i + 1] {
                    consecutive_repeats += 1;
                }
            }

            if consecutive_repeats > 0 || node_counts.values().any(|&c| c > 5) {
                has_repeats = true;
            }
        }

        if has_repeats {
            eprintln!("[VALIDATION INFO] Graph has repeated nodes in paths (this is VALID for representing structural variation)");
        }

        true // Always pass - repeated nodes are valid
    }

    /// Validate that path hashes match expected values
    pub fn validate_path_hashes(&self, expected_hashes: &HashMap<String, String>, _phase: &str) -> bool {
        let current_hashes = self.compute_all_path_hashes();
        let mut all_match = true;

        for (name, expected_hash) in expected_hashes {
            if let Some(current_hash) = current_hashes.get(name) {
                if current_hash != expected_hash {
                    eprintln!("  ERROR: Path {} hash changed!", name);
                    eprintln!("    Expected: {}", expected_hash);
                    eprintln!("    Got:      {}", current_hash);
                    all_match = false;
                } else {
                    eprintln!("  ✓ Path {} sequence preserved", name);
                }
            } else {
                eprintln!("  ERROR: Path {} missing!", name);
                all_match = false;
            }
        }

        all_match
    }

    /// Verify that all edges needed for paths exist in the graph
    pub fn verify_path_edges(&mut self, verbose: bool) {
        let mut missing_edges = Vec::new();
        let mut added_edges = 0;

        for path in &self.paths {
            for i in 0..path.steps.len().saturating_sub(1) {
                let from = path.steps[i];
                let to = path.steps[i + 1];
                let edge = BiEdge::new(from, to);
                let complement = BiEdge::new(to.flip(), from.flip());

                // Check if neither the edge nor its complement exists
                if !self.edges.contains(&edge) && !self.edges.contains(&complement) {
                    missing_edges.push((path.name.clone(), from, to));
                    // Add the missing edge as-is (not in canonical form)
                    self.edges.insert(edge);
                    added_edges += 1;
                }
            }
        }
        
        if verbose && !missing_edges.is_empty() {
            eprintln!("WARNING: Found {} missing edges needed for paths", missing_edges.len());
            for (path_name, from, to) in missing_edges.iter().take(10) {
                eprintln!("  Path {}: edge {} -> {} was missing", path_name, from, to);
            }
            if missing_edges.len() > 10 {
                eprintln!("  ... and {} more", missing_edges.len() - 10);
            }
            eprintln!("Added {} missing edges", added_edges);
        }
    }

    /// Perform bidirected topological sort using modified Kahn's algorithm
    /// This is a direct port of the odgi topological_order algorithm
    pub fn topological_sort(
        &mut self,
        use_heads: bool,
        use_tails: bool,
        verbose: bool,
    ) -> Vec<Handle> {
        let mut sorted = Vec::new();
        
        if self.nodes.is_empty() {
            return sorted;
        }

        // Create mapping of all possible handles (both orientations for each node)
        let mut handle_to_idx = HashMap::default();
        let mut idx_to_handle = Vec::new();
        let mut idx = 0;
        
        // Collect all node IDs in sorted order for deterministic behavior
        let node_ids: Vec<_> = self.nodes.iter()
            .enumerate()
            .filter_map(|(id, n)| if n.is_some() { Some(id) } else { None })
            .collect();

        for node_id in &node_ids {
            // Forward orientation
            let fwd = Handle::forward(*node_id);
            handle_to_idx.insert(fwd, idx);
            idx_to_handle.push(fwd);
            idx += 1;
            
            // Reverse orientation
            let rev = Handle::reverse(*node_id);
            handle_to_idx.insert(rev, idx);
            idx_to_handle.push(rev);
            idx += 1;
        }
        
        let total_handles = idx_to_handle.len();
        
        // S - set of handles ready to be processed
        let mut s = HashSet::default();
        
        // Track which handles have been visited
        let mut visited = vec![false; total_handles];
        
        // Seeds for cycle breaking
        let mut seeds = HashMap::default();
        
        // Track masked edges (simulating edge removal)
        let mut masked_edges = HashSet::default();
        
        // Find head and tail nodes if requested
        if use_heads {
            for &node_id in &node_ids {
                let handle = Handle::forward(node_id);
                // Check if this node has any incoming edges on its left side
                let mut has_left_edges = false;
                
                // Check all edges where this node is the target
                for edge in &self.edges {
                    if edge.to.node_id() == node_id && !edge.to.is_reverse() {
                        // Edge comes to forward orientation (left side)
                        has_left_edges = true;
                        break;
                    }
                    if edge.to.node_id() == node_id && edge.to.is_reverse() {
                        // Edge comes to reverse orientation (which is right side of forward)
                        continue;
                    }
                    // Also check edges from this node going backward (self loops)
                    if edge.from.node_id() == node_id && edge.from.is_reverse() && edge.to.node_id() == node_id && !edge.to.is_reverse() {
                        has_left_edges = true;
                        break;
                    }
                }
                
                if !has_left_edges {
                    s.insert(handle);
                }
            }
        } else if use_tails {
            for &node_id in &node_ids {
                let handle = Handle::forward(node_id);
                // Check if this node has any outgoing edges on its right side
                let mut has_right_edges = false;
                
                for edge in &self.edges {
                    if edge.from.node_id() == node_id && !edge.from.is_reverse() {
                        // Edge goes from forward orientation (right side)
                        has_right_edges = true;
                        break;
                    }
                }
                
                if !has_right_edges {
                    s.insert(handle);
                }
            }
        }
        
        // Main topological sort loop
        while visited.iter().filter(|&&v| v).count() < self.nodes.len() || !s.is_empty() {
            // If S is empty, we need to find a new seed
            if s.is_empty() {
                // First try seeds collected during traversal
                let mut found_seed = false;
                for (&handle, &_) in &seeds {
                    let idx = handle_to_idx[&handle];
                    if !visited[idx] {
                        s.insert(handle);
                        found_seed = true;
                        break;
                    }
                }
                
                // If no seeds, pick any unvisited node (lowest ID for determinism)
                if !found_seed {
                    for &handle in &idx_to_handle {
                        let idx = handle_to_idx[&handle];
                        if !visited[idx] && !handle.is_reverse() {
                            // Prefer forward orientation
                            s.insert(handle);
                            found_seed = true;
                            break;
                        }
                    }
                    
                    // If still nothing, try reverse orientations
                    if !found_seed {
                        for &handle in &idx_to_handle {
                            let idx = handle_to_idx[&handle];
                            if !visited[idx] {
                                s.insert(handle);
                                break;
                            }
                        }
                    }
                }
            }
            
            // Process handles in S
            while !s.is_empty() {
                // Get a handle from S (use minimum for determinism)
                let handle = *s.iter().min().unwrap();
                s.remove(&handle);
                
                let idx = handle_to_idx[&handle];
                if visited[idx] {
                    continue;
                }
                
                // Mark as visited and add to sorted order
                visited[idx] = true;
                // Only add forward orientations to final result
                if !handle.is_reverse() {
                    sorted.push(handle);
                }
                
                // Look at edges from the left side of this handle
                for edge in self.edges.clone() {
                    // Check edges coming into this handle from the left
                    if edge.to == handle && !masked_edges.contains(&edge) {
                        // Mask this edge
                        masked_edges.insert(edge);
                        
                        // The source of this edge might have been a cycle entry point
                        // No need to process further for left edges
                    }
                }
                
                // Look at edges from the right side of this handle
                let edges_to_check: Vec<_> = self.edges.iter().cloned().collect();
                for edge in edges_to_check {
                    if edge.from == handle && !masked_edges.contains(&edge) {
                        // Mask this edge
                        masked_edges.insert(edge);
                        
                        let next_handle = edge.to;
                        let next_idx = *handle_to_idx.get(&next_handle).unwrap_or(&total_handles);
                        
                        if next_idx < total_handles && !visited[next_idx] {
                            // Check if this handle has any other unmasked incoming edges
                            let mut has_unmasked_incoming = false;
                            for other_edge in &self.edges {
                                if other_edge.to == next_handle && 
                                   !masked_edges.contains(other_edge) &&
                                   other_edge != &edge {
                                    has_unmasked_incoming = true;
                                    break;
                                }
                            }
                            
                            if !has_unmasked_incoming {
                                // No more incoming edges, add to S
                                s.insert(next_handle);
                            } else {
                                // Still has incoming edges, mark as potential seed
                                seeds.insert(next_handle, true);
                            }
                        }
                    }
                }
            }
        }
        
        if verbose {
            println!("Topological sort completed: {} nodes ordered", sorted.len());
        }
        
        sorted
    }

    /// Build a map of node_id -> earliest position in any path
    /// This is used to prioritize nodes based on path order during topological sort
    fn build_path_position_map(&self) -> HashMap<usize, usize> {
        let mut position_map: HashMap<usize, usize> = HashMap::default();

        for path in &self.paths {
            for (pos, handle) in path.steps.iter().enumerate() {
                let node_id = handle.node_id();
                // Keep the minimum position (earliest occurrence)
                position_map.entry(node_id)
                    .and_modify(|existing_pos: &mut usize| *existing_pos = (*existing_pos).min(pos))
                    .or_insert(pos);
            }
        }

        position_map
    }

    /// Find all nodes with no edges on their left sides (heads)
    /// In a bidirected graph, we check for incoming edges to the forward handle's left side
    /// A handle is a head if no edges come INTO it (to its left side)
    ///
    /// Since gfasort stores only one form of each edge (either edge or complement),
    /// we need to check both:
    /// 1. Direct: edge.to == fwd_handle (edge stored in original form)
    /// 2. Complement: If original is X -> A+ but stored as complement A- -> X-,
    ///    then edge.from == A- = fwd_handle.flip()
    ///
    /// Heads are sorted by their earliest position in paths for path-aware sorting
    pub fn find_head_nodes(&self) -> Vec<Handle> {
        // Mark, in one pass over the edges, every node whose forward handle has
        // an incoming edge on its left side (ODGI's follow_edges(handle, true)):
        // direct form X -> n+ (edge.to == n+) or complement form n- -> X
        // (edge.from == n-).
        let mut has_left_incoming = vec![false; self.nodes.len()];
        for edge in &self.edges {
            for handle in [edge.to, edge.from.flip()] {
                if !handle.is_reverse() {
                    if let Some(flag) = has_left_incoming.get_mut(handle.node_id()) {
                        *flag = true;
                    }
                }
            }
        }

        let mut heads: Vec<Handle> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(node_id, node_opt)| node_opt.is_some() && !has_left_incoming[*node_id])
            .map(|(node_id, _)| Handle::forward(node_id))
            .collect();

        // Sort by path position for path-aware topological sorting
        // Nodes that appear earlier in paths are processed first
        let path_positions = self.build_path_position_map();
        heads.sort_by_key(|h| {
            (
                path_positions.get(&h.node_id()).copied().unwrap_or(usize::MAX),
                h.node_id()
            )
        });

        heads
    }
    
    /// Find all nodes with no edges on their right sides (tails)
    pub fn find_tail_nodes(&self) -> Vec<Handle> {
        let mut tails = Vec::new();

        for (node_id, node_opt) in self.nodes.iter().enumerate() {
            if node_opt.is_none() {
                continue;
            }
            let forward_handle = Handle::forward(node_id);
            let mut has_outgoing = false;
            
            // Check if any edge goes FROM this handle
            for edge in &self.edges {
                if edge.from == forward_handle {
                    has_outgoing = true;
                    break;
                }
            }
            
            if !has_outgoing {
                tails.push(forward_handle);
            }
        }
        
        // Sort for deterministic behavior
        tails.sort_by_key(|h| h.node_id());
        tails
    }

    /// Count how many edges go forward (low ID -> high ID) vs backward (high ID -> low ID)
    pub fn count_edge_directions(&self) -> (usize, usize) {
        let mut forward = 0;
        let mut backward = 0;
        for edge in &self.edges {
            if edge.from.node_id() < edge.to.node_id() {
                forward += 1;
            } else if edge.from.node_id() > edge.to.node_id() {
                backward += 1;
            }
            // Same node ID edges (self-loops) are not counted
        }
        (forward, backward)
    }

    /// Exact ODGI topological_order algorithm
    /// This is a modified Kahn's algorithm that can handle cycles and bidirected graphs
    /// Enhanced with path-aware ordering: prioritizes nodes based on their path positions
    pub fn exact_odgi_topological_order(
        &self,
        use_heads: bool,
        use_tails: bool,
        verbose: bool,
    ) -> Vec<Handle> {
        let mut sorted = Vec::new();

        if self.nodes.is_empty() {
            return sorted;
        }

        // S - set of oriented handles ready to be processed
        // Using BTreeSet for deterministic ordering (ODGI behavior)
        let mut s: BTreeSet<Handle> = BTreeSet::new();

        // Track which nodes have been visited (not handles, nodes!)
        let mut visited_nodes = HashSet::default();

        // Unvisited - track which handles haven't been processed yet.
        // Ordered, so the lowest unvisited handle is its first element.
        let mut unvisited = BTreeSet::new();
        for (node_id, node_opt) in self.nodes.iter().enumerate() {
            if node_opt.is_some() {
                // Both orientations start as unvisited
                unvisited.insert(Handle::forward(node_id));
                unvisited.insert(Handle::reverse(node_id));
            }
        }

        // Seeds for breaking cycles, taken lowest handle first (like ODGI)
        let mut seeds: BTreeSet<Handle> = BTreeSet::new();

        // Index the edges once, in ODGI's deterministic iteration order (by
        // from, then to). For a handle h, `incoming[h]` holds the edges that
        // enter h (stored X -> h, or complement h' -> X') and `outgoing[h]`
        // the edges that leave h (stored h -> X, or complement X' -> h'), as
        // indices into `edges`, in that order.
        let mut edges: Vec<BiEdge> = self.edges.iter().copied().collect();
        edges.sort_unstable();
        let mut incoming: HashMap<Handle, Vec<usize>> = HashMap::default();
        let mut outgoing: HashMap<Handle, Vec<usize>> = HashMap::default();
        for (i, edge) in edges.iter().enumerate() {
            incoming.entry(edge.to).or_default().push(i);
            if edge.from.flip() != edge.to {
                incoming.entry(edge.from.flip()).or_default().push(i);
            }
            outgoing.entry(edge.from).or_default().push(i);
            if edge.to.flip() != edge.from {
                outgoing.entry(edge.to.flip()).or_default().push(i);
            }
        }
        let no_edges: Vec<usize> = Vec::new();

        // Track masked (logically removed) edges, by index into `edges`
        let mut masked = vec![false; edges.len()];

        // Initialize with heads or tails if requested
        // ODGI: "Dump all the heads into the oriented set, rather than having them as seeds."
        // This ensures we process all heads before any cycle-breaking seeds
        if use_heads {
            let heads = self.find_head_nodes();
            if verbose && !heads.is_empty() {
                eprintln!("[exact_odgi] Adding {} head nodes to ready set", heads.len());
            }
            for head in heads {
                s.insert(head);
                unvisited.remove(&head);
                unvisited.remove(&head.flip());
            }
        } else if use_tails {
            let tails = self.find_tail_nodes();
            if verbose && !tails.is_empty() {
                eprintln!("[exact_odgi] Adding {} tail nodes to ready set", tails.len());
            }
            for tail in tails {
                s.insert(tail);
                unvisited.remove(&tail);
                unvisited.remove(&tail.flip());
            }
        }
        
        // Main loop - continue until all nodes are visited
        while !unvisited.is_empty() || !s.is_empty() {
            
            // If S is empty, need to pick a seed to break into a cycle
            if s.is_empty() {
                // First try previously identified seeds
                // ODGI uses a while loop to keep trying seeds until one is unvisited

                // Process seeds in NODE ID ORDER (like ODGI)
                while s.is_empty() {
                    let Some(handle) = seeds.pop_first() else { break };  // Lowest node ID
                    if unvisited.contains(&handle) {
                        s.insert(handle);
                        unvisited.remove(&handle);
                        unvisited.remove(&handle.flip());
                        if verbose {
                            eprintln!("[exact_odgi] Using seed: node {} orient {}",
                                     handle.node_id(),
                                     if handle.is_reverse() { "-" } else { "+" });
                        }
                    }
                    // Whether used or not, the seed is removed (ODGI behavior)
                }
                
                // If no seeds available or all were visited, pick arbitrary unvisited handle
                // Use NODE ID order (not path order) to preserve SGD layout
                // ODGI picks lowest node ID to maintain existing ordering
                if s.is_empty() && !unvisited.is_empty() {
                    // Handle with lowest node ID, forward orientation first
                    let min_handle = *unvisited.first().unwrap();

                    s.insert(min_handle);
                    unvisited.remove(&min_handle);
                    unvisited.remove(&min_handle.flip());
                    if verbose {
                        eprintln!("[exact_odgi] Using arbitrary: node {} orient {}",
                                 min_handle.node_id(),
                                 if min_handle.is_reverse() { "-" } else { "+" });
                    }
                }
            }
            
            // Process handles in S
            while !s.is_empty() {
                // Get minimum handle for deterministic behavior (BTreeSet maintains order)
                let handle = *s.iter().next().unwrap();
                s.remove(&handle);

                // ODGI always processes nodes in forward orientation, regardless of
                // how we reached them. This is critical for matching ODGI's behavior.
                let forward_handle = Handle::forward(handle.node_id());

                // Emit the node (only once per node, when we see it first)
                if visited_nodes.insert(handle.node_id()) {
                    // We emit the forward orientation when we first visit a node
                    sorted.push(forward_handle);
                    if verbose {
                        eprintln!("[exact_odgi] Emitting node {}", handle.node_id());
                    }
                }

                // ODGI: Only mask incoming edges from ALREADY VISITED nodes
                // This handles edges from cycle entry points that were visited earlier
                for &i in incoming.get(&forward_handle).unwrap_or(&no_edges) {
                    if !masked[i] {
                        let edge = &edges[i];
                        // Source node of this incoming edge: edge.from for the
                        // direct form, edge.to for the complement form
                        let source_node_id = if edge.to == forward_handle {
                            edge.from.node_id()
                        } else {
                            edge.to.node_id()
                        };

                        // Only mask if source node is already visited (not in unvisited)
                        let source_forward = Handle::forward(source_node_id);
                        if !unvisited.contains(&source_forward) && !unvisited.contains(&source_forward.flip()) {
                            masked[i] = true;
                            if verbose {
                                eprintln!("[exact_odgi]   Masking incoming edge from visited node: {} {} -> {} {}",
                                         edge.from.node_id(),
                                         if edge.from.is_reverse() { "-" } else { "+" },
                                         edge.to.node_id(),
                                         if edge.to.is_reverse() { "-" } else { "+" });
                            }
                        }
                    }
                }

                // Look at edges going out from this handle (forward edges)
                // ODGI always follows edges from forward orientation
                for &i in outgoing.get(&forward_handle).unwrap_or(&no_edges) {
                    if !masked[i] {
                        masked[i] = true;
                        let edge = &edges[i];
                        // Direct form leads to edge.to, complement form to edge.from'
                        let next_handle = if edge.from == forward_handle {
                            edge.to
                        } else {
                            edge.from.flip()
                        };

                        if verbose {
                            eprintln!("[exact_odgi]   Processing outgoing edge: {} {} -> {} {}",
                                     edge.from.node_id(),
                                     if edge.from.is_reverse() { "-" } else { "+" },
                                     edge.to.node_id(),
                                     if edge.to.is_reverse() { "-" } else { "+" });
                        }

                        // Only process if not yet visited
                        if unvisited.contains(&next_handle) {
                            // Check if next_handle has any other unmasked incoming edges
                            let has_unmasked_incoming = incoming
                                .get(&next_handle)
                                .unwrap_or(&no_edges)
                                .iter()
                                .any(|&j| !masked[j]);

                            if !has_unmasked_incoming {
                                // No more incoming edges, ready to process
                                s.insert(next_handle);
                                unvisited.remove(&next_handle);
                                unvisited.remove(&next_handle.flip());
                                if verbose {
                                    eprintln!("[exact_odgi]     Adding to S: node {} orient {}",
                                             next_handle.node_id(),
                                             if next_handle.is_reverse() { "-" } else { "+" });
                                }
                            } else {
                                // Still has dependencies, mark as potential seed for cycle breaking
                                seeds.insert(next_handle);
                                if verbose {
                                    eprintln!("[exact_odgi]     Marking as seed: node {} orient {}",
                                             next_handle.node_id(),
                                             if next_handle.is_reverse() { "-" } else { "+" });
                                }
                            }
                        }
                    }
                }
            }
        }
        
        if verbose {
            eprintln!("[exact_odgi] Topological sort complete: {} nodes", sorted.len());
        }
        
        sorted
    }

    /// Priority-based topological sort that preserves existing layout order
    ///
    /// When multiple nodes are ready to be emitted, picks the one with the
    /// lowest rank in `priority_order` (typically the node_order from SGD).
    /// This preserves the good layout from SGD while still respecting edge directions.
    pub fn priority_topological_order(
        &self,
        priority_order: &[usize],  // node_ids in priority order (lower index = higher priority)
        use_heads: bool,
        reverse_edges: bool,  // If true, follow edges backwards (for graphs with backward edges)
        verbose: bool,
    ) -> Vec<Handle> {
        let mut sorted = Vec::new();

        if self.nodes.is_empty() {
            return sorted;
        }

        // Build rank map: node_id -> rank (position in priority_order)
        // Lower rank = should be emitted first
        let mut rank: HashMap<usize, usize> = HashMap::default();
        for (i, &node_id) in priority_order.iter().enumerate() {
            rank.insert(node_id, i);
        }

        // For nodes not in priority_order, assign high rank (will be processed last)
        let max_rank = priority_order.len();

        // S - set of oriented handles ready to be processed
        // Using BinaryHeap with Reverse to get min-heap behavior (lowest rank first)
        // The tuple is (rank, is_reverse, node_id) for tie-breaking
        let mut s: BinaryHeap<Reverse<(usize, bool, usize)>> = BinaryHeap::new();

        // Track which nodes have been visited
        let mut visited_nodes = HashSet::default();

        // Unvisited - track which handles haven't been processed yet
        let mut unvisited = HashSet::default();
        for (node_id, node_opt) in self.nodes.iter().enumerate() {
            if node_opt.is_some() {
                unvisited.insert(Handle::forward(node_id));
                unvisited.insert(Handle::reverse(node_id));
            }
        }

        // Seeds for breaking cycles
        let mut seeds: Vec<Handle> = Vec::new();

        // Track masked (logically removed) edges
        let mut masked_edges = HashSet::default();

        // Helper to insert handle into priority queue
        let insert_handle = |s: &mut BinaryHeap<Reverse<(usize, bool, usize)>>,
                            h: Handle,
                            rank: &HashMap<usize, usize>,
                            max_rank: usize| {
            let r = *rank.get(&h.node_id()).unwrap_or(&max_rank);
            s.push(Reverse((r, h.is_reverse(), h.node_id())));
        };

        // Check if edges are mostly backward (high ID -> low ID)
        let (fwd, bwd) = self.count_edge_directions();
        let reverse_mode = reverse_edges || (bwd > fwd * 2);  // Mostly backward edges

        // Initialize with heads or tails depending on edge direction
        if use_heads {
            if reverse_mode {
                // Use tails and follow edges backwards
                let tails = self.find_tail_nodes();
                if verbose {
                    eprintln!("[priority_topo] REVERSE mode: {} tail nodes (edges: {} fwd, {} bwd)",
                             tails.len(), fwd, bwd);
                }
                for tail in tails {
                    insert_handle(&mut s, tail, &rank, max_rank);
                    unvisited.remove(&tail);
                    unvisited.remove(&tail.flip());
                }
            } else {
                let heads = self.find_head_nodes();
                if verbose && !heads.is_empty() {
                    eprintln!("[priority_topo] Adding {} head nodes to ready set", heads.len());
                }
                for head in heads {
                    insert_handle(&mut s, head, &rank, max_rank);
                    unvisited.remove(&head);
                    unvisited.remove(&head.flip());
                }
            }
        }

        // Main loop
        while !unvisited.is_empty() || !s.is_empty() {

            // If S is empty, need to pick a seed to break into a cycle
            if s.is_empty() {
                let mut found_seed = false;

                // Process seeds by priority (lowest rank first)
                if !seeds.is_empty() {
                    seeds.sort_by_key(|h| {
                        (*rank.get(&h.node_id()).unwrap_or(&max_rank), h.is_reverse())
                    });
                    let handle = seeds.remove(0);
                    if unvisited.contains(&handle) {
                        insert_handle(&mut s, handle, &rank, max_rank);
                        unvisited.remove(&handle);
                        unvisited.remove(&handle.flip());
                        found_seed = true;
                        if verbose {
                            eprintln!("[priority_topo] Using seed: node {} (rank {})",
                                     handle.node_id(),
                                     rank.get(&handle.node_id()).unwrap_or(&max_rank));
                        }
                    }
                }

                // If no seeds available, pick unvisited handle with lowest rank
                if !found_seed && !unvisited.is_empty() {
                    let min_handle = unvisited.iter()
                        .min_by_key(|h| {
                            (*rank.get(&h.node_id()).unwrap_or(&max_rank), h.is_reverse())
                        })
                        .cloned()
                        .unwrap();

                    insert_handle(&mut s, min_handle, &rank, max_rank);
                    unvisited.remove(&min_handle);
                    unvisited.remove(&min_handle.flip());
                    if verbose {
                        eprintln!("[priority_topo] Using arbitrary: node {} (rank {})",
                                 min_handle.node_id(),
                                 rank.get(&min_handle.node_id()).unwrap_or(&max_rank));
                    }
                }
            }

            // Process handles in S (by priority)
            while let Some(Reverse((_, is_rev, node_id))) = s.pop() {
                let handle = if is_rev {
                    Handle::reverse(node_id)
                } else {
                    Handle::forward(node_id)
                };

                // Emit the node (only once per node)
                if visited_nodes.insert(handle.node_id()) {
                    sorted.push(Handle::forward(handle.node_id()));
                    if verbose {
                        eprintln!("[priority_topo] Emitting node {} (rank {})",
                                 handle.node_id(),
                                 rank.get(&handle.node_id()).unwrap_or(&max_rank));
                    }
                }

                // Sort edges for deterministic iteration
                let mut edges_vec: Vec<_> = self.edges.iter().cloned().collect();
                edges_vec.sort_by_key(|e| (e.from.node_id(), e.from.is_reverse(), e.to.node_id(), e.to.is_reverse()));

                // Helper: check if edge goes TO handle (in normal mode)
                // In reverse mode, this checks FROM (we swap semantics)
                let check_incoming = |edge: &BiEdge, h: Handle| -> bool {
                    if reverse_mode {
                        // "Incoming" in reverse = outgoing in normal
                        edge.from == h || edge.to == h.flip()
                    } else {
                        edge.to == h || edge.from == h.flip()
                    }
                };

                // Helper: check if edge goes FROM handle (in normal mode)
                // In reverse mode, this checks TO (we swap semantics)
                let check_outgoing = |edge: &BiEdge, h: Handle| -> bool {
                    if reverse_mode {
                        // "Outgoing" in reverse = incoming in normal
                        edge.to == h || edge.from == h.flip()
                    } else {
                        edge.from == h || edge.to == h.flip()
                    }
                };

                // Helper: get the next handle when following an "outgoing" edge
                // In reverse mode, we follow edges backwards
                let get_next_handle = |edge: &BiEdge, h: Handle| -> Handle {
                    if reverse_mode {
                        // Follow edge backwards: go to the source
                        if edge.to == h {
                            edge.from
                        } else {
                            edge.to.flip()
                        }
                    } else {
                        // Follow edge forwards: go to the destination
                        if edge.from == h {
                            edge.to
                        } else {
                            edge.from.flip()
                        }
                    }
                };

                // Mask "incoming" edges (or "outgoing" in reverse mode)
                for edge in &edges_vec {
                    if check_incoming(edge, handle) && !masked_edges.contains(edge) {
                        masked_edges.insert(edge.clone());
                    }
                }

                // Process "outgoing" edges (or "incoming" in reverse mode)
                for edge in &edges_vec {
                    if check_outgoing(edge, handle) && !masked_edges.contains(edge) {
                        masked_edges.insert(edge.clone());
                        let next_handle = get_next_handle(edge, handle);

                        if unvisited.contains(&next_handle) {
                            // Check if next_handle has any other unmasked "incoming" edges
                            let mut has_unmasked_incoming = false;

                            for other_edge in &edges_vec {
                                if check_incoming(other_edge, next_handle) &&
                                   !masked_edges.contains(other_edge) {
                                    has_unmasked_incoming = true;
                                    break;
                                }
                            }

                            if !has_unmasked_incoming {
                                // No more incoming edges, ready to process
                                insert_handle(&mut s, next_handle, &rank, max_rank);
                                unvisited.remove(&next_handle);
                                unvisited.remove(&next_handle.flip());
                            } else {
                                // Still has dependencies, mark as potential seed
                                if !seeds.contains(&next_handle) {
                                    seeds.push(next_handle);
                                }
                            }
                        }
                    }
                }
            }
        }

        if verbose {
            eprintln!("[priority_topo] Complete: {} nodes", sorted.len());
        }

        // Check if we should reverse based on priority order
        // Only do this if NOT already in reverse_mode (which handles direction properly)
        if !reverse_mode && !sorted.is_empty() && priority_order.len() > 1 {
            let mut in_order = 0;
            let mut out_of_order = 0;

            for i in 1..sorted.len() {
                let prev_rank = rank.get(&sorted[i-1].node_id()).copied().unwrap_or(max_rank);
                let curr_rank = rank.get(&sorted[i].node_id()).copied().unwrap_or(max_rank);
                if prev_rank < curr_rank {
                    in_order += 1;
                } else {
                    out_of_order += 1;
                }
            }

            if out_of_order > in_order {
                if verbose {
                    eprintln!("[priority_topo] Reversing output (in_order={}, out_of_order={})",
                             in_order, out_of_order);
                }
                sorted.reverse();
            }
        }

        sorted
    }

    /// Local topological sort refinement
    /// Instead of global topological sort, this does local swaps to fix
    /// backward edges while preserving the overall SGD layout.
    /// max_distance: only fix backward edges where from-to distance is <= this value
    pub fn local_topological_refinement(
        &self,
        initial_order: &[usize],  // node_ids in current order
        max_distance: usize,
        verbose: bool,
    ) -> Vec<Handle> {
        if initial_order.is_empty() {
            return Vec::new();
        }

        // Build position map: node_id -> position in order
        let mut pos: HashMap<usize, usize> = HashMap::default();
        for (i, &node_id) in initial_order.iter().enumerate() {
            pos.insert(node_id, i);
        }

        // Current order (will be modified in place)
        let mut order: Vec<usize> = initial_order.to_vec();

        // Build adjacency list: node -> list of targets
        let mut adjacency: HashMap<usize, Vec<usize>> = HashMap::default();
        // Build reverse adjacency: node -> list of sources
        let mut rev_adjacency: HashMap<usize, Vec<usize>> = HashMap::default();

        for edge in &self.edges {
            let from_id = edge.from.node_id();
            let to_id = edge.to.node_id();
            adjacency.entry(from_id).or_default().push(to_id);
            rev_adjacency.entry(to_id).or_default().push(from_id);
        }

        // Helper to count backward edges for a node at a given position
        let count_backward = |node_id: usize, node_pos: usize, pos: &HashMap<usize, usize>,
                              adj: &HashMap<usize, Vec<usize>>, rev_adj: &HashMap<usize, Vec<usize>>| -> usize {
            let mut count = 0;
            // Count outgoing edges that are backward
            if let Some(targets) = adj.get(&node_id) {
                for &t in targets {
                    if let Some(&tp) = pos.get(&t) {
                        if tp < node_pos { count += 1; }
                    }
                }
            }
            // Count incoming edges that are backward
            if let Some(sources) = rev_adj.get(&node_id) {
                for &s in sources {
                    if let Some(&sp) = pos.get(&s) {
                        if sp > node_pos { count += 1; }
                    }
                }
            }
            count
        };

        let (initial_fwd, initial_bwd) = self.count_edge_directions_for_order(&order);
        if verbose {
            eprintln!("[local_topo] Initial: {} forward, {} backward edges", initial_fwd, initial_bwd);
        }

        // Single pass: for each backward edge, try swapping adjacent pairs
        // Only swap if it reduces or maintains total backward edges
        let max_passes = 10;
        for pass in 0..max_passes {
            let mut swaps_this_pass = 0;

            // Find all backward edges and try to fix them
            let mut backward_edges: Vec<(usize, usize)> = Vec::new();
            for edge in &self.edges {
                let from_id = edge.from.node_id();
                let to_id = edge.to.node_id();
                if let (Some(&fp), Some(&tp)) = (pos.get(&from_id), pos.get(&to_id)) {
                    if fp > tp {  // backward edge
                        let dist = fp - tp;
                        if dist <= max_distance {
                            backward_edges.push((from_id, to_id));
                        }
                    }
                }
            }

            // Sort by distance (smallest first - easiest to fix)
            backward_edges.sort_by_key(|(from, to)| {
                let fp = pos.get(from).unwrap();
                let tp = pos.get(to).unwrap();
                fp - tp
            });

            for (from_id, to_id) in backward_edges {
                let from_pos = *pos.get(&from_id).unwrap();
                let to_pos = *pos.get(&to_id).unwrap();

                // Already fixed by earlier swap
                if from_pos <= to_pos { continue; }

                // Try bubble sort: swap from_id toward to_id one position at a time
                // Only accept swaps that don't increase total backward edges
                let mut current_pos = from_pos;
                while current_pos > to_pos {
                    let swap_pos = current_pos - 1;
                    let other_id = order[swap_pos];

                    // Count backward edges before swap
                    let before_from = count_backward(from_id, current_pos, &pos, &adjacency, &rev_adjacency);
                    let before_other = count_backward(other_id, swap_pos, &pos, &adjacency, &rev_adjacency);
                    let before = before_from + before_other;

                    // Count backward edges after swap
                    let after_from = count_backward(from_id, swap_pos, &pos, &adjacency, &rev_adjacency);
                    let after_other = count_backward(other_id, current_pos, &pos, &adjacency, &rev_adjacency);
                    let after = after_from + after_other;

                    // Only swap if it improves or maintains
                    if after <= before {
                        order.swap(current_pos, swap_pos);
                        pos.insert(from_id, swap_pos);
                        pos.insert(other_id, current_pos);
                        current_pos = swap_pos;
                        swaps_this_pass += 1;
                    } else {
                        break;  // Can't improve further
                    }
                }
            }

            if verbose && swaps_this_pass > 0 {
                let (fwd, bwd) = self.count_edge_directions_for_order(&order);
                eprintln!("[local_topo] Pass {}: {} swaps, now {} fwd, {} bwd",
                         pass + 1, swaps_this_pass, fwd, bwd);
            }

            if swaps_this_pass == 0 { break; }
        }

        let (final_fwd, final_bwd) = self.count_edge_directions_for_order(&order);
        if verbose {
            eprintln!("[local_topo] Complete: {} forward, {} backward edges", final_fwd, final_bwd);
        }

        // Convert to handles
        order.iter().map(|&id| Handle::forward(id)).collect()
    }

    /// Count forward/backward edges for a given node order
    fn count_edge_directions_for_order(&self, order: &[usize]) -> (usize, usize) {
        let mut pos: HashMap<usize, usize> = HashMap::default();
        for (i, &node_id) in order.iter().enumerate() {
            pos.insert(node_id, i);
        }

        let mut forward = 0;
        let mut backward = 0;
        for edge in &self.edges {
            let from_pos = pos.get(&edge.from.node_id());
            let to_pos = pos.get(&edge.to.node_id());
            if let (Some(&fp), Some(&tp)) = (from_pos, to_pos) {
                if fp < tp {
                    forward += 1;
                } else if fp > tp {
                    backward += 1;
                }
            }
        }
        (forward, backward)
    }

    /// Apply the exact ODGI topological ordering to renumber nodes
    pub fn apply_exact_odgi_ordering(&mut self, verbose: bool) {
        // Use heads only to match ODGI's default 's' topological sort
        let ordering = self.exact_odgi_topological_order(true, false, verbose);
        self.apply_ordering(ordering, verbose);
    }

    /// Apply a node ordering to renumber the graph
    pub fn apply_ordering(&mut self, ordering: Vec<Handle>, verbose: bool) {
        if ordering.is_empty() {
            return;
        }

        if verbose {
            eprintln!("\n[apply_ordering] Received ordering with {} handles:", ordering.len());
            for (i, handle) in ordering.iter().enumerate() {
                eprintln!("  Position {}: Node {}{}",
                         i, handle.node_id(),
                         if handle.is_reverse() { "-" } else { "+" });
            }
        }

        // Create old to new ID mapping
        let mut old_to_new = HashMap::default();
        for (new_idx, handle) in ordering.iter().enumerate() {
            old_to_new.insert(handle.node_id(), new_idx + 1); // 1-based IDs
        }

        if verbose {
            eprintln!("\n[apply_ordering] Old-to-new ID mapping:");
            let mut mapping_vec: Vec<_> = old_to_new.iter().collect();
            mapping_vec.sort_by_key(|(old_id, _)| **old_id);
            for (old_id, new_id) in mapping_vec {
                eprintln!("  {} -> {}", old_id, new_id);
            }
        }

        // Update nodes - only iterate through the nodes we're actually remapping
        let max_new_id = old_to_new.values().max().copied().unwrap_or(0);
        let mut new_nodes = vec![None; max_new_id + 1];

        for (&old_id, &new_id) in &old_to_new {
            if let Some(Some(node)) = self.nodes.get(old_id) {
                let mut new_node = node.clone();
                new_node.id = new_id;
                new_node.rank = Some((new_id - 1) as u64); // 0-based rank
                new_nodes[new_id] = Some(new_node);
            }
        }
        self.nodes = new_nodes;

        // Update edges
        let mut new_edges = HashSet::default();
        for edge in self.edges.drain() {
            if let (Some(&new_from), Some(&new_to)) = (
                old_to_new.get(&edge.from.node_id()),
                old_to_new.get(&edge.to.node_id()),
            ) {
                let new_edge = BiEdge::new(
                    Handle::new(new_from, edge.from.is_reverse()),
                    Handle::new(new_to, edge.to.is_reverse()),
                );
                new_edges.insert(new_edge);
            }
        }
        self.edges = new_edges;

        // Update paths
        for path in &mut self.paths {
            if verbose {
                eprintln!("\n[apply_ordering] Updating path '{}':", path.name);
                eprintln!("  Before: {:?}",
                         path.steps.iter()
                             .map(|h| format!("{}{}", h.node_id(), if h.is_reverse() { "-" } else { "+" }))
                             .collect::<Vec<_>>());
            }

            for handle in &mut path.steps {
                if let Some(&new_id) = old_to_new.get(&handle.node_id()) {
                    *handle = Handle::new(new_id, handle.is_reverse());
                }
            }

            if verbose {
                eprintln!("  After:  {:?}",
                         path.steps.iter()
                             .map(|h| format!("{}{}", h.node_id(), if h.is_reverse() { "-" } else { "+" }))
                             .collect::<Vec<_>>());
            }
        }

        if verbose {
            eprintln!("\n[apply_ordering] Applied ordering: renumbered {} nodes\n", old_to_new.len());
        }
    }
}

/// Paths as linked lists of steps, with the steps and edges on each node,
/// so that merging a chain reads and rewrites only the steps and edges on
/// its nodes instead of every path and edge.
struct CompactionIndex {
    /// Per path, per step: its handle, the next live step (`END` after the
    /// last), and whether it is still live. A merge keeps the first step of
    /// a chain occurrence and unlinks the others.
    handles: Vec<Vec<Handle>>,
    next: Vec<Vec<usize>>,
    live: Vec<Vec<bool>>,
    /// Steps on each node, as (path, step); stale once a merge rewrites them
    steps_on_node: HashMap<usize, Vec<(usize, usize)>>,
    /// Edges on each node; stale once an edge is removed
    edges_on_node: HashMap<usize, Vec<BiEdge>>,
}

impl CompactionIndex {
    const END: usize = usize::MAX;

    fn new(graph: &BidirectedGraph) -> Self {
        let mut steps_on_node: HashMap<usize, Vec<(usize, usize)>> = HashMap::default();
        for (path, p) in graph.paths.iter().enumerate() {
            for (step, handle) in p.steps.iter().enumerate() {
                steps_on_node.entry(handle.node_id()).or_default().push((path, step));
            }
        }
        let mut index = CompactionIndex {
            handles: graph.paths.iter().map(|p| p.steps.clone()).collect(),
            next: graph
                .paths
                .iter()
                .map(|p| (1..=p.steps.len()).map(|s| if s < p.steps.len() { s } else { Self::END }).collect())
                .collect(),
            live: graph.paths.iter().map(|p| vec![true; p.steps.len()]).collect(),
            steps_on_node,
            edges_on_node: HashMap::default(),
        };
        for &edge in &graph.edges {
            index.add_edge(edge);
        }
        index
    }

    fn add_edge(&mut self, edge: BiEdge) {
        self.edges_on_node.entry(edge.from.node_id()).or_default().push(edge);
        if edge.to.node_id() != edge.from.node_id() {
            self.edges_on_node.entry(edge.to.node_id()).or_default().push(edge);
        }
    }

    /// Edges recorded on `nodes`, possibly removed since, possibly repeated
    fn edges_on(&self, nodes: &HashSet<usize>) -> Vec<BiEdge> {
        nodes
            .iter()
            .filter_map(|node| self.edges_on_node.get(node))
            .flatten()
            .copied()
            .collect()
    }

    fn handle(&self, path: usize, step: usize) -> Handle {
        self.handles[path][step]
    }

    /// Live steps on `nodes`, in path order
    fn steps_on(&self, nodes: &HashSet<usize>) -> Vec<(usize, usize)> {
        let mut steps: Vec<(usize, usize)> = nodes
            .iter()
            .filter_map(|node| self.steps_on_node.get(node))
            .flatten()
            .copied()
            .filter(|&(path, step)| {
                self.live[path][step] && nodes.contains(&self.handles[path][step].node_id())
            })
            .collect();
        steps.sort_unstable();
        steps.dedup();
        steps
    }

    /// The steps of `chain` if the path spells it from `step` on
    fn match_chain(&self, path: usize, step: usize, chain: &[Handle]) -> Option<Vec<usize>> {
        let mut steps = Vec::with_capacity(chain.len());
        let mut current = step;
        for &handle in chain {
            if current == Self::END || self.handles[path][current] != handle {
                return None;
            }
            steps.push(current);
            current = self.next[path][current];
        }
        Some(steps)
    }

    /// Replace consecutive `steps` of a path by one step on `handle`
    fn replace(&mut self, path: usize, steps: &[usize], handle: Handle) {
        let (&first, rest) = steps.split_first().expect("a chain occurrence has steps");
        let last = *steps.last().expect("a chain occurrence has steps");
        self.handles[path][first] = handle;
        self.next[path][first] = self.next[path][last];
        for &step in rest {
            self.live[path][step] = false;
        }
        self.steps_on_node.entry(handle.node_id()).or_default().push((path, first));
    }

    /// Write the live steps back to the paths
    fn write_paths(&self, paths: &mut [BiPath]) {
        for (path, p) in paths.iter_mut().enumerate() {
            let mut steps = Vec::with_capacity(p.steps.len());
            let mut current = if p.steps.is_empty() { Self::END } else { 0 };
            while current != Self::END {
                steps.push(self.handles[path][current]);
                current = self.next[path][current];
            }
            p.steps = steps;
        }
    }
}

/// Convert orientation-aware alignments to edges
pub fn alignment_to_edges(
    query_handle: Handle,
    target_handle: Handle,
    _query_len: usize,
    _target_len: usize,
    is_reverse_alignment: bool,
) -> Vec<BiEdge> {
    let mut edges = Vec::new();

    // For reverse alignments, we need to flip one of the handles
    let (from_handle, to_handle) = if is_reverse_alignment {
        (query_handle, target_handle.flip())
    } else {
        (query_handle, target_handle)
    };

    // Add edge from end of query to start of target
    edges.push(BiEdge::new(from_handle, to_handle));

    edges
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simple_components_start_at_chain_head() {
        // Chain 2 -> 1 -> 3: iteration reaches node 1 first, mid-chain
        let mut graph = BidirectedGraph::new();
        for id in 1..=3 {
            graph.add_node(id, b"ACGT".to_vec());
        }
        graph.add_edge(Handle::forward(2), Handle::forward(1));
        graph.add_edge(Handle::forward(1), Handle::forward(3));
        graph.build_path("p".to_string(), vec![(2, false), (1, false), (3, false)]);
        let components = graph.find_simple_components();
        assert_eq!(
            components,
            vec![vec![
                Handle::forward(2),
                Handle::forward(1),
                Handle::forward(3)
            ]]
        );
    }

    #[test]
    fn test_bidirected_graph_creation() {
        let mut graph = BidirectedGraph::new();

        // Add nodes
        graph.add_node(1, b"ATCG".to_vec());
        graph.add_node(2, b"GCTA".to_vec());

        // Add edges with different orientations
        graph.add_edge(Handle::forward(1), Handle::forward(2));
        graph.add_edge(Handle::forward(1), Handle::reverse(2));

        assert_eq!(graph.node_count(), 2);
        assert_eq!(graph.edges.len(), 2);
    }

    #[test]
    fn test_sequence_retrieval() {
        let mut graph = BidirectedGraph::new();
        graph.add_node(1, b"ATCG".to_vec());

        // Forward sequence
        assert_eq!(
            graph.get_sequence(Handle::forward(1)),
            Some(b"ATCG".to_vec())
        );

        // Reverse complement sequence
        assert_eq!(
            graph.get_sequence(Handle::reverse(1)),
            Some(b"CGAT".to_vec())
        );
    }

    #[test]
    fn test_path_with_orientations() {
        let mut graph = BidirectedGraph::new();
        graph.add_node(1, b"ATG".to_vec());
        graph.add_node(2, b"CGA".to_vec());
        graph.add_node(3, b"TAC".to_vec());

        // Build a path that traverses nodes in different orientations
        graph.build_path(
            "test_path".to_string(),
            vec![
                (1, false), // Forward
                (2, true),  // Reverse
                (3, false), // Forward
            ],
        );

        assert_eq!(graph.paths.len(), 1);
        let path = &graph.paths[0];
        assert_eq!(path.steps.len(), 3);
        assert!(!path.steps[0].is_reverse());
        assert!(path.steps[1].is_reverse());
        assert!(!path.steps[2].is_reverse());
    }

    #[test]
    fn test_gfa_output() {
        let mut graph = BidirectedGraph::new();
        graph.add_node(1, b"ATCG".to_vec());
        graph.add_node(2, b"GCTA".to_vec());

        graph.add_edge(Handle::forward(1), Handle::reverse(2));
        graph.build_path("path1".to_string(), vec![(1, false), (2, true)]);

        let mut output = Vec::new();
        graph.write_gfa(&mut output).unwrap();
        let gfa_str = String::from_utf8(output).unwrap();

        assert!(gfa_str.contains("S\t1\tATCG"));
        assert!(gfa_str.contains("S\t2\tGCTA"));
        assert!(gfa_str.contains("L\t1\t+\t2\t-\t0M"));
        assert!(gfa_str.contains("P\tpath1\t1+,2-\t*"));
    }
}
