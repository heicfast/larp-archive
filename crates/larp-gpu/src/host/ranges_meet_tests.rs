use super::ranges_meet;

#[test]
fn ranges_meet_matches_half_open_overlap_for_sorted_nested_ranges() {
    let intervals: Vec<(usize, usize)> = (0..=3)
        .flat_map(|start| (start..=3).map(move |end| (start, end)))
        .collect();

    let mut sets = vec![Vec::new()];
    for &first in &intervals {
        sets.push(vec![first]);
        for &second in &intervals {
            if second.0 < first.0 {
                continue;
            }
            sets.push(vec![first, second]);
            for &third in &intervals {
                if third.0 < second.0 {
                    continue;
                }
                sets.push(vec![first, second, third]);
            }
        }
    }

    let mut saw_overlap = false;
    let mut saw_disjoint = false;
    for left in &sets {
        for right in &sets {
            let expected = left.iter().any(|&(from, to)| {
                from < to
                    && right.iter().any(|&(other_from, other_to)| {
                        other_from < other_to && from < other_to && other_from < to
                    })
            });
            saw_overlap |= expected;
            saw_disjoint |= !expected;
            assert_eq!(
                ranges_meet(left, right),
                expected,
                "left={left:?}, right={right:?}"
            );
        }
    }
    assert!(saw_overlap);
    assert!(saw_disjoint);
}
