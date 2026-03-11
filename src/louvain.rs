/// Single-level Louvain community detection on an undirected unweighted graph.
/// Returns (community_ids, num_communities). IDs are compacted and sorted by
/// community size (largest community = 0).

pub fn louvain_communities(n: usize, adj: &[Vec<u32>]) -> (Vec<u32>, u32) {
    if n == 0 {
        return (Vec::new(), 0);
    }

    let mut community: Vec<u32> = (0..n as u32).collect();

    // Degree of each node
    let deg: Vec<f64> = adj.iter().map(|a| a.len() as f64).collect();
    let m: f64 = deg.iter().sum::<f64>() / 2.0;
    if m < 1.0 {
        return (vec![0; n], 1);
    }
    let inv_m = 1.0 / m;
    let inv_2m2 = 1.0 / (2.0 * m * m);

    // Sum of degrees for each community
    let mut sigma_tot: Vec<f64> = deg.clone();

    // Scratch buffer for per-node community edge counts: (community_id, edge_count)
    let mut comm_edges: Vec<(u32, f64)> = Vec::with_capacity(16);

    let mut pass = 0;
    loop {
        let mut moves = 0u32;
        pass += 1;

        for i in 0..n {
            let ci = community[i];
            let ki = deg[i];
            if ki == 0.0 {
                continue;
            }

            // Count edges from i to each neighboring community
            comm_edges.clear();
            let mut ki_own: f64 = 0.0;

            for &j in &adj[i] {
                let cj = community[j as usize];
                if cj == ci {
                    ki_own += 1.0;
                } else if let Some(entry) = comm_edges.iter_mut().find(|(c, _)| *c == cj) {
                    entry.1 += 1.0;
                } else {
                    comm_edges.push((cj, 1.0));
                }
            }

            // Cost of removing i from its current community
            let remove_cost = ki_own * inv_m - ki * (sigma_tot[ci as usize] - ki) * inv_2m2;

            let mut best_comm = ci;
            let mut best_gain: f64 = 0.0;

            for &(cj, ki_cj) in &comm_edges {
                let gain = ki_cj * inv_m - ki * sigma_tot[cj as usize] * inv_2m2;
                let delta = gain - remove_cost;
                if delta > best_gain {
                    best_gain = delta;
                    best_comm = cj;
                }
            }

            if best_comm != ci {
                sigma_tot[ci as usize] -= ki;
                sigma_tot[best_comm as usize] += ki;
                community[i] = best_comm;
                moves += 1;
            }
        }

        if moves == 0 || pass >= 20 {
            break;
        }
    }

    // Compact and sort by size (largest = 0)
    compact_by_size(&mut community)
}

fn compact_by_size(community: &mut [u32]) -> (Vec<u32>, u32) {
    let n = community.len();

    // Count members per raw community ID
    let mut counts: Vec<(u32, u32)> = Vec::new(); // (raw_id, count)
    for &c in community.iter() {
        if let Some(entry) = counts.iter_mut().find(|(id, _)| *id == c) {
            entry.1 += 1;
        } else {
            counts.push((c, 1));
        }
    }

    // Sort by count descending
    counts.sort_by(|a, b| b.1.cmp(&a.1));

    // Build mapping: raw_id -> new_id
    let max_raw = community.iter().copied().max().unwrap_or(0) as usize;
    let mut mapping = vec![0u32; max_raw + 1];
    for (new_id, &(raw_id, _)) in counts.iter().enumerate() {
        mapping[raw_id as usize] = new_id as u32;
    }

    // Apply mapping
    let result: Vec<u32> = community.iter().map(|&c| mapping[c as usize]).collect();
    let num = counts.len() as u32;

    (result, num)
}
