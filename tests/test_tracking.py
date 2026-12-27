from crowdveil.tracking import box_iou, cluster_tracklets, cosine


def test_box_iou():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert box_iou((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0
    # 50% overlap region: (10,10,10,10) vs (0,0,10,10) → inter=100? no: (10..15)*(10..15)
    assert 0.0 < box_iou((0, 0, 10, 10), (5, 5, 10, 10)) < 1.0


def test_cosine():
    assert cosine([1, 0], [1, 0]) == 1.0
    assert cosine([1, 0], [0, 1]) == 0.0
    assert cosine([1, 0], [-1, 0]) == -1.0


def test_cluster_tracklets():
    embeddings = [
        [1.0, 0.0, 0.0],
        [0.95, 0.05, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.95, 0.05],
    ]
    clusters = cluster_tracklets(embeddings, threshold=0.9)
    assert len(clusters) == 2
    assert set(clusters[0]) == {0, 1}
    assert set(clusters[1]) == {2, 3}


def test_cosine_threshold_isolation():
    embeddings = [[1.0, 0.0], [0.5, 0.866], [0.0, 1.0]]
    # 0.5/0.866/0.0 has cosine 0.5 with first, 0.866 with second
    clusters = cluster_tracklets(embeddings, threshold=1.0)
    assert len(clusters) == 3
