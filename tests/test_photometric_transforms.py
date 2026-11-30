import pytest
import torch

from roof_segmentation.datasets.transforms import build_transforms


def apply(specifications, image=None):
    image = torch.tensor([[[0.0, 0.25, 0.5, 0.75, 1.0]]]) if image is None else image
    valid = torch.ones_like(image, dtype=torch.bool)
    generator = torch.Generator().manual_seed(42)
    for transform in build_transforms(specifications):
        image, result_valid = transform(image, valid, generator)
        assert result_valid is valid
    return image


@pytest.mark.parametrize(('spec', 'expected'), [
    ({'name': 'exposure', 'stops': 1}, [0, .5, 1, 1, 1]),
    ({'name': 'exposure', 'stops': -1}, [0, .125, .25, .375, .5]),
    ({'name': 'gain', 'factor': 2, 'offset': -.25}, [0, .25, .75, 1, 1]),
    ({'name': 'gamma', 'gamma': 2}, [0, .0625, .25, .5625, 1]),
    ({'name': 'brightness', 'factor': .5}, [0, .125, .25, .375, .5]),
    ({'name': 'contrast', 'factor': 0}, [.5, .5, .5, .5, .5]),
    ({'name': 'contrast', 'factor': 2}, [0, 0, .5, 1, 1]),
])
def test_photometric_values_and_unchanged_validity(spec, expected):
    assert torch.allclose(apply([spec]), torch.tensor([[expected]]))
    assert len(build_transforms([spec], training=False)) == 1


def test_transform_order_changes_clipped_result():
    gain, exposure = {'name': 'gain', 'factor': 2}, {'name': 'exposure', 'stops': -1}
    assert not torch.equal(apply([gain, exposure]), apply([exposure, gain]))


@pytest.mark.parametrize('spec', [
    {'name': 'exposure', 'stops': float('nan')}, {'name': 'exposure', 'stops': 17},
    {'name': 'gain', 'factor': -1}, {'name': 'gain', 'offset': float('inf')},
    {'name': 'gamma', 'gamma': 0}, {'name': 'gamma', 'gamma': float('nan')},
    {'name': 'brightness', 'factor': -1}, {'name': 'contrast', 'factor': float('nan')},
])
def test_bad_photometric_parameters(spec):
    with pytest.raises(ValueError):
        build_transforms([spec])


@pytest.mark.parametrize('name', ['exposure', 'gain', 'gamma', 'brightness', 'contrast'])
def test_photometry_rejects_normalized_input(name):
    with pytest.raises(ValueError, match='before normalize'):
        apply([{'name': name}], torch.tensor([[[-1.0, 1.0]]]))


def test_contrast_mean_ignores_invalid_pixels():
    image = torch.tensor([[[0.0, .2, .8]]]).expand(3, -1, -1)
    valid = torch.tensor([[[False, True, True]]])
    transform = build_transforms([{'name': 'contrast', 'factor': 0}])[0]
    result, returned_valid = transform(image, valid, torch.Generator())
    assert torch.allclose(result, torch.full_like(image, .5))
    assert returned_valid is valid


def test_grayscale_then_color_jitter_handles_pure_white_float32_rounding():
    # Antialiased 768->256 bilinear resize overshoots 1.0 by 1 ULP in float32 on pure white pixels.
    from roof_segmentation.datasets.transforms import resize
    white = resize(torch.ones((3, 768, 768), dtype=torch.float32), 256)
    result = apply([{'name': 'grayscale'}, {'name': 'color_jitter', 'brightness': 0.1, 'contrast': 0.1}], white)
    assert result.shape == (1, 256, 256) and result.min() >= 0.0 and result.max() <= 1.0

