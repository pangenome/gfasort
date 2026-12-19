use gfasort::*;
use std::path::Path;

#[test]
fn test_load_simple_gfa() {
    let test_file = "tests/data/simple.gfa";
    if !Path::new(test_file).exists() {
        eprintln!("Skipping test - file not found: {}", test_file);
        return;
    }

    let graph = gfa_parser::load_gfa(Path::new(test_file))
        .expect("Failed to load GFA");

    println!("Loaded graph: {} nodes, {} edges, {} paths",
             graph.node_count(), graph.edges.len(), graph.paths.len());

    assert!(graph.node_count() > 0, "Graph should have nodes");
    assert!(!graph.edges.is_empty(), "Graph should have edges");
}

#[test]
fn test_ygs_sort_simple() {
    let test_file = "tests/data/simple.gfa";
    if !Path::new(test_file).exists() {
        eprintln!("Skipping test - file not found: {}", test_file);
        return;
    }

    let mut graph = gfa_parser::load_gfa(Path::new(test_file))
        .expect("Failed to load GFA");

    let original_node_count = graph.node_count();
    let original_edge_count = graph.edges.len();

    println!("Before sorting: {} nodes, {} edges",
             original_node_count, original_edge_count);

    // Sort with Ygs pipeline
    let params = YgsParams::from_graph(&graph, 2, 2);
    ygs_sort(&mut graph, &params);

    println!("After sorting: {} nodes, {} edges",
             graph.node_count(), graph.edges.len());

    // Graph structure should be preserved
    assert_eq!(graph.node_count(), original_node_count,
               "Node count should not change");
    assert_eq!(graph.edges.len(), original_edge_count,
               "Edge count should not change");
}

#[test]
fn test_ygs_determinism() {
    let test_file = "tests/data/simple.gfa";
    if !Path::new(test_file).exists() {
        eprintln!("Skipping test - file not found: {}", test_file);
        return;
    }

    let graph1 = gfa_parser::load_gfa(Path::new(test_file))
        .expect("Failed to load GFA");
    let graph2 = graph1.clone();

    let mut sorted1 = graph1.clone();
    let mut sorted2 = graph2.clone();

    let params = YgsParams::from_graph(&sorted1, 0, 2);

    ygs_sort(&mut sorted1, &params);
    ygs_sort(&mut sorted2, &params);

    // Compare node orders
    for (i, (n1, n2)) in sorted1.nodes.iter().zip(sorted2.nodes.iter()).enumerate() {
        match (n1, n2) {
            (Some(node1), Some(node2)) => {
                assert_eq!(node1.id, node2.id,
                          "Node IDs should match at position {}", i);
                assert_eq!(node1.sequence, node2.sequence,
                          "Sequences should match at position {}", i);
            }
            (None, None) => {}
            _ => panic!("Node presence mismatch at position {}", i),
        }
    }

    println!("✓ Determinism test passed - both runs produced identical results");
}

#[test]
fn test_sgd_only() {
    let test_file = "tests/data/simple.gfa";
    if !Path::new(test_file).exists() {
        eprintln!("Skipping test - file not found: {}", test_file);
        return;
    }

    let mut graph = gfa_parser::load_gfa(Path::new(test_file))
        .expect("Failed to load GFA");

    let params = YgsParams::from_graph(&graph, 2, 2);

    // Run only SGD
    sgd_sort_only(&mut graph, params.path_sgd, 2);

    assert!(graph.node_count() > 0, "Graph should still have nodes after SGD");
    println!("✓ SGD completed successfully");
}

#[test]
fn test_groom_only() {
    let test_file = "tests/data/simple.gfa";
    if !Path::new(test_file).exists() {
        eprintln!("Skipping test - file not found: {}", test_file);
        return;
    }

    let mut graph = gfa_parser::load_gfa(Path::new(test_file))
        .expect("Failed to load GFA");

    // Run only grooming
    groom_only(&mut graph, 2);

    assert!(graph.node_count() > 0, "Graph should still have nodes after grooming");
    println!("✓ Grooming completed successfully");
}

#[test]
fn test_topological_sort_only() {
    let test_file = "tests/data/simple.gfa";
    if !Path::new(test_file).exists() {
        eprintln!("Skipping test - file not found: {}", test_file);
        return;
    }

    let mut graph = gfa_parser::load_gfa(Path::new(test_file))
        .expect("Failed to load GFA");

    // Run only topological sort
    topological_sort_only(&mut graph, 2);

    assert!(graph.node_count() > 0, "Graph should still have nodes after topo sort");
    println!("✓ Topological sort completed successfully");
}

#[test]
fn test_drb1_graph() {
    let test_file = "tests/data/DRB1-3123.gfa";
    if !Path::new(test_file).exists() {
        eprintln!("Skipping test - file not found: {}", test_file);
        return;
    }

    let mut graph = gfa_parser::load_gfa(Path::new(test_file))
        .expect("Failed to load GFA");

    println!("DRB1 graph: {} nodes, {} edges, {} paths",
             graph.node_count(), graph.edges.len(), graph.paths.len());

    let original_nodes = graph.node_count();

    // Sort with reduced iterations for faster testing
    let mut params = YgsParams::from_graph(&graph, 2, 4);
    params.path_sgd.iter_max = 10; // Reduce iterations for testing

    ygs_sort(&mut graph, &params);

    assert_eq!(graph.node_count(), original_nodes,
               "Node count should be preserved");

    println!("✓ DRB1 graph sorted successfully");
}

#[test]
fn test_write_and_reload() {
    use tempfile::NamedTempFile;

    let test_file = "tests/data/simple.gfa";
    if !Path::new(test_file).exists() {
        eprintln!("Skipping test - file not found: {}", test_file);
        return;
    }

    let mut graph = gfa_parser::load_gfa(Path::new(test_file))
        .expect("Failed to load GFA");

    // Sort the graph
    let params = YgsParams::from_graph(&graph, 0, 2);
    ygs_sort(&mut graph, &params);

    // Write to temporary file
    let temp_file = NamedTempFile::new().expect("Failed to create temp file");
    gfa_parser::write_gfa(&graph, temp_file.path())
        .expect("Failed to write GFA");

    // Reload and compare
    let reloaded = gfa_parser::load_gfa(temp_file.path())
        .expect("Failed to reload GFA");

    assert_eq!(graph.node_count(), reloaded.node_count(),
               "Node counts should match after reload");
    assert_eq!(graph.edges.len(), reloaded.edges.len(),
               "Edge counts should match after reload");

    println!("✓ Write and reload test passed");
}

/// Two independent loads of the same GFA must sort and write to the same
/// bytes. With std's RandomState each load hashed differently, so edge
/// (L line) order and node order changed from run to run.
#[test]
fn test_written_gfa_is_reproducible() {
    let test_file = Path::new("tests/data/DRB1-3123.gfa");
    let run = || {
        let mut graph = gfa_parser::load_gfa(test_file).expect("Failed to load GFA");
        let params = YgsParams::from_graph(&graph, 0, 1);
        ygs_sort(&mut graph, &params);
        let mut out = Vec::new();
        graph.write_gfa(&mut out).expect("Failed to write GFA");
        out
    };
    let first = run();
    for _ in 0..3 {
        assert!(run() == first, "sorted GFA differs between identical runs");
    }
}

/// Grooming and topological sort index the edges once instead of scanning
/// all of them for every node. The written graph must stay byte-identical to
/// the scanning implementation (gfasort 4a8ff00), whose SHA-256 is pinned here.
#[test]
fn test_groom_and_topological_sort_match_reference() {
    use sha2::{Digest, Sha256};
    let test_file = Path::new("tests/data/DRB1-3123.gfa");
    let sorted_sha256 = |step: fn(&mut BidirectedGraph, u8)| {
        let mut graph = gfa_parser::load_gfa(test_file).expect("Failed to load GFA");
        step(&mut graph, 0);
        let mut out = Vec::new();
        graph.write_gfa(&mut out).expect("Failed to write GFA");
        format!("{:x}", Sha256::digest(&out))
    };
    assert_eq!(
        sorted_sha256(groom_only),
        "9b24e3888ae0913434fb2968c4e86956b51d61e3ced4d4f3bb9bea1318d2ef79"
    );
    assert_eq!(
        sorted_sha256(topological_sort_only),
        "1c3b42b8984eb1f34a7381655ca2322ae29b731b9b8c43da3e68810b5f1abe8d"
    );
}

/// DRB1-3123.gfa with every node cut into one node per base, so that unchop
/// has chains to merge.
fn chopped_drb1() -> BidirectedGraph {
    let graph = gfa_parser::load_gfa(Path::new("tests/data/DRB1-3123.gfa")).expect("Failed to load GFA");
    let mut chopped = BidirectedGraph::new();
    // Base node ids of each original node, in sequence order
    let mut bases: Vec<Vec<usize>> = vec![Vec::new(); graph.nodes.len()];
    let mut next_id = 1;
    for (id, node) in graph.nodes.iter().enumerate() {
        let Some(node) = node else { continue };
        for &base in &node.sequence {
            chopped.add_node(next_id, vec![base]);
            bases[id].push(next_id);
            next_id += 1;
        }
        for pair in bases[id].windows(2) {
            chopped.add_edge(Handle::forward(pair[0]), Handle::forward(pair[1]));
        }
    }
    // Leave a node from its last base forward or its first base in reverse,
    // enter it at its first base forward or its last base in reverse
    let exit = |h: Handle| match h.is_reverse() {
        false => Handle::forward(*bases[h.node_id()].last().unwrap()),
        true => Handle::reverse(bases[h.node_id()][0]),
    };
    let entry = |h: Handle| exit(h.flip()).flip();
    let mut edges: Vec<BiEdge> = graph.edges.iter().copied().collect();
    edges.sort_unstable();
    for edge in edges {
        chopped.add_edge(exit(edge.from), entry(edge.to));
    }
    for path in &graph.paths {
        let mut steps = Vec::new();
        for step in &path.steps {
            let ids = &bases[step.node_id()];
            if step.is_reverse() {
                steps.extend(ids.iter().rev().map(|&id| (id, true)));
            } else {
                steps.extend(ids.iter().map(|&id| (id, false)));
            }
        }
        chopped.build_path(path.name.clone(), steps);
    }
    chopped
}

/// Unchop indexes path steps and edges once per round instead of scanning
/// every path and edge for every merged chain. S and P lines, and the set of
/// L lines, must stay identical to the scanning implementation (gfasort
/// d639f50), whose SHA-256 is pinned here. The order of L lines follows the
/// insertion history of the edge hash set, so L lines are sorted first.
#[test]
fn test_unchop_matches_reference() {
    use sha2::{Digest, Sha256};
    let mut graph = chopped_drb1();
    let chopped_nodes = graph.node_count();
    unchop_only(&mut graph, 0);
    assert!(graph.node_count() < chopped_nodes, "unchop merged no chain");
    let mut out = Vec::new();
    graph.write_gfa(&mut out).expect("Failed to write GFA");
    let text = String::from_utf8(out).expect("GFA is UTF-8");
    let (mut links, other): (Vec<&str>, Vec<&str>) = text.lines().partition(|l| l.starts_with("L\t"));
    links.sort_unstable();
    let canonical = other.iter().chain(links.iter()).map(|l| format!("{l}\n")).collect::<String>();
    assert_eq!(
        format!("{:x}", Sha256::digest(canonical.as_bytes())),
        "78f494da999ba7c8d454920d102211925121f46f81bd2f79ba8d53c925cac473"
    );
}

/// Path 1,2,3,2,3,4: chain 2-3 becomes one node stepped twice, so the 3->2 edge must become its self-loop.
#[test]
fn test_unchop_keeps_loop_over_chain() {
    let mut graph = BidirectedGraph::new();
    for (id, base) in [(1, b'A'), (2, b'C'), (3, b'G'), (4, b'T')] {
        graph.add_node(id, vec![base]);
    }
    for (from, to) in [(1, 2), (2, 3), (3, 2), (3, 4)] {
        graph.add_edge(Handle::forward(from), Handle::forward(to));
    }
    graph.build_path("p".into(), [1, 2, 3, 2, 3, 4].iter().map(|&id| (id, false)).collect());
    unchop_only(&mut graph, 0);
    let steps = &graph.paths[0].steps;
    assert_eq!(steps.len(), 4, "chain 2-3 not merged");
    assert!(steps.windows(2).all(|w| graph.has_edge(w[0], w[1])), "path step without edge");
}

/// Deterministic path SGD gives the same layout in rayon pools of 1, 3 and 8 threads.
#[test]
fn test_deterministic_sgd_same_for_any_thread_count() {
    let graph = gfa_parser::load_gfa(Path::new("tests/data/DRB1-3123.gfa")).expect("Failed to load GFA");
    let orders: Vec<Vec<Handle>> = [1, 3, 8]
        .iter()
        .map(|&t| {
            let mut params = YgsParams::from_graph(&graph, 0, t).path_sgd;
            params.deterministic = true;
            let pool = rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap();
            pool.install(|| path_sgd_sort(&graph, params))
        })
        .collect();
    assert!(!orders[0].is_empty());
    assert_eq!(orders[0], orders[1]);
    assert_eq!(orders[0], orders[2]);
}
