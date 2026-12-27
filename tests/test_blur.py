from crowdveil.blur import blur_strength, gaussian_kernel, pad_box, pixelate_cell


def test_pad_box_center():
    box = pad_box(100, 100, 50, 50, 0.20, 500, 500)
    # 50 * 1.4 = 70
    assert box.x == 90 and box.y == 90
    assert box.w == 70 and box.h == 70


def test_pad_box_clamped_to_frame():
    box = pad_box(0, 0, 40, 40, 0.2, 30, 30)
    assert box.x >= 0 and box.y >= 0
    assert box.x + box.w <= 30


def test_gaussian_kernel_odd_and_floor():
    assert gaussian_kernel(100) % 2 == 1
    assert gaussian_kernel(10) >= 31


def test_pixelate_cell_floor():
    assert pixelate_cell(10) >= 14
    assert pixelate_cell(200) >= 36


def test_blur_strength_styles():
    assert blur_strength("mask", 100)["style"] == "mask"
    assert blur_strength("pixelate", 100)["cell"] >= 18
    assert blur_strength("gaussian", 100)["kernel"] >= 31
