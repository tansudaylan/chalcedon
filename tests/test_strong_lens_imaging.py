import numpy as np
import pytest

from chalcedon import LensModel, LightModel, PixelGrid, PSF, ImageModel
from chalcedon.imaging import magnitude2amplitude, make_grid_with_coordtransform


@pytest.mark.parametrize('magnitude', [
    21.3,
    np.float32(22.7),
    np.array([18.2, 22.7, np.nan], dtype=np.float32),
    np.ma.array([18.2, 22.7], mask=[False, True]),
])
def test_magnitude2cps_preserves_values_types_and_mask_behavior(magnitude, monkeypatch):
    from unittest.mock import Mock
    import chalcedon.imaging as imaging
    from tdpy.astro import flux_from_magnitude_at_zeropoint

    shared = Mock(wraps=flux_from_magnitude_at_zeropoint)
    monkeypatch.setattr(imaging, 'flux_from_magnitude_at_zeropoint', shared)
    expected = 10.0**(-0.4 * (np.asarray(magnitude) - 25.3))
    actual = imaging.magnitude2cps(magnitude, 25.3)
    np.testing.assert_array_equal(actual, expected)
    assert type(actual) is type(expected)
    assert np.asarray(actual).dtype == np.asarray(expected).dtype
    shared.assert_called_once()
    assert not np.ma.isMaskedArray(shared.call_args.args[0])


def test_magnitude2cps_uses_tdpy():
    import subprocess
    import sys

    code = '''
import numpy as np
import tdpy.astro
import tdpy.util
assert callable(tdpy.astro.flux_from_magnitude_at_zeropoint)
import chalcedon.imaging as imaging
magnitude = np.ma.array([18.2, 22.7], mask=[False, True])
expected = 10.0**(-0.4 * (np.asarray(magnitude) - 25.3))
actual = imaging.magnitude2cps(magnitude, 25.3)
np.testing.assert_array_equal(actual, expected)
assert type(actual) is type(expected)
assert actual.dtype == expected.dtype
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('cps', [
    2.5,
    np.float32(0.3),
    np.array([0.3, 10., np.nan, np.inf], dtype=np.float32),
    np.ma.array([1., 10.], mask=[False, True]),
])
def test_cps2magnitude_preserves_values_types_and_masks(cps, monkeypatch):
    from unittest.mock import Mock
    import chalcedon.imaging as imaging
    from tdpy.astro import magnitude_from_flux_at_zeropoint

    assert imaging._magnitude_from_flux_at_zeropoint is magnitude_from_flux_at_zeropoint
    shared = Mock(wraps=magnitude_from_flux_at_zeropoint)
    monkeypatch.setattr(imaging, '_magnitude_from_flux_at_zeropoint', shared)
    expected = 25.3 - 2.5 * np.log10(cps)
    actual = imaging.cps2magnitude(cps, 25.3)
    np.testing.assert_array_equal(np.ma.getdata(actual), np.ma.getdata(expected))
    np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
    assert type(actual) is type(expected)
    assert np.asarray(actual).dtype == np.asarray(expected).dtype
    shared.assert_called_once_with(cps, 25.3, zeropoint_first=True)


@pytest.mark.parametrize('cps', [0., -1., [1., 0.], np.ma.array([1., -1.], mask=[False, True])])
def test_cps2magnitude_retains_nonpositive_rejection(cps):
    from chalcedon.imaging import cps2magnitude

    with pytest.raises(ValueError, match='Count rate must be positive'):
        cps2magnitude(cps, 25.3)


def test_cps2magnitude_uses_shared_tdpy():
    import subprocess
    import sys

    code = '''
import numpy as np
import tdpy.astro
import tdpy.util
assert callable(tdpy.astro.magnitude_from_flux_at_zeropoint)
import chalcedon.imaging as imaging
values = np.ma.array([1., 10.], mask=[False, True])
expected = 25.3 - 2.5 * np.log10(values)
actual = imaging.cps2magnitude(values, 25.3)
np.testing.assert_array_equal(np.ma.getdata(actual), np.ma.getdata(expected))
np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
assert type(actual) is type(expected)
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_native_light_profiles_have_correct_total_flux_normalization():
    light = LightModel(['SERSIC_ELLIPSE'])
    parameters = [{'R_sersic': 0.3, 'n_sersic': 1.0, 'e1': 0.2, 'e2': 0.1, 'magnitude': 23.0}]
    normalized = magnitude2amplitude(light, parameters, 25.0)

    assert light.total_flux(normalized)[0] == pytest.approx(10.0**0.8)
    assert 'magnitude' in parameters[0]


def test_native_image_ray_shooting_and_pieces_produce_an_einstein_ring():
    geometry = make_grid_with_coordtransform(101, 0.04)
    grid = PixelGrid(101, 101, geometry[2], geometry[3], geometry[6])
    model = ImageModel(grid, PSF(), LensModel(['SIS']), LightModel(['GAUSSIAN']), LightModel(['GAUSSIAN']),
                       kwargs_numerics={'supersampling_factor': 3})
    mass = [{'theta_E': 1.0}]
    source = [{'amp': 1.0, 'sigma': 0.05}]
    lens_light = [{'amp': 0.1, 'sigma': 0.3}]
    image = model.image(mass, source, lens_light)
    source_piece = model.source_surface_brightness(source, mass)
    lens_piece = model.lens_surface_brightness(lens_light)

    np.testing.assert_allclose(image, source_piece + lens_piece)
    coordinates = geometry[0].reshape(101, 101), geometry[1].reshape(101, 101)
    radii = np.hypot(*coordinates)
    assert radii.ravel()[source_piece.argmax()] == pytest.approx(1.0, abs=0.05)
    assert source_piece.sum() > 1.0
    assert source_piece[50, 50] < 1e-20


def test_multiple_source_planes_render_a_shared_physical_mass_distribution():
    from astropy.cosmology import Planck18

    geometry = make_grid_with_coordtransform(31, 0.05)
    grid = PixelGrid(31, 31, geometry[2], geometry[3], geometry[6])
    reference_redshift = 2.0
    lens = LensModel(['CONVERGENCE', 'CONVERGENCE'], multi_plane=True,
                     lens_redshift_list=[0.3, 0.8], z_source=reference_redshift, cosmo=Planck18)
    parameters = [{'kappa': 0.1}, {'kappa': 0.2}]
    sources = [{'amp': 1.0, 'sigma': 0.1, 'center_x': 0.08},
               {'amp': 0.6, 'sigma': 0.16, 'center_y': -0.1}]
    source_redshifts = [0.5, 1.5]
    renderer = ImageModel(grid, PSF(), lens, LightModel(['GAUSSIAN', 'GAUSSIAN']),
                          LightModel([]), source_redshift_list=source_redshifts)
    actual = renderer.image(parameters, sources, [])
    distance = Planck18.comoving_distance
    reference = distance(reference_redshift).value
    lens_distances = [distance(redshift).value for redshift in (0.3, 0.8)]
    physical = [value['kappa'] * reference / (reference - position)
                for value, position in zip(parameters, lens_distances)]
    second_position = 1.0 - physical[0] * (lens_distances[1] - lens_distances[0]) / lens_distances[1]
    expected = np.zeros(31 * 31)
    for redshift, source in zip(source_redshifts, sources):
        source_distance = distance(redshift).value
        factor = 1.0
        for position, strength, ray_position in zip(lens_distances, physical, [1.0, second_position]):
            if position < source_distance:
                factor -= strength * ray_position * (source_distance - position) / source_distance
        expected += LightModel(['GAUSSIAN']).surface_brightness(
            geometry[0] * factor, geometry[1] * factor, [source],
        ) * grid.pixel_area
    np.testing.assert_allclose(actual, expected.reshape(31, 31), rtol=1e-13, atol=1e-15)


def test_multiple_source_rendering_preserves_psf_additivity_and_lens_light():
    from astropy.cosmology import Planck18

    geometry = make_grid_with_coordtransform(31, 0.05)
    grid = PixelGrid(31, 31, geometry[2], geometry[3], geometry[6])
    lens = LensModel(['SIS'], multi_plane=True, lens_redshift_list=[0.3], z_source=2.0, cosmo=Planck18)
    psf = PSF('GAUSSIAN', fwhm=0.1)
    light = LightModel(['GAUSSIAN'])
    sources = [{'amp': 1.0, 'sigma': 0.08}, {'amp': 0.6, 'sigma': 0.12}]
    source_redshifts = [0.2, 1.5]
    numerics = {'supersampling_factor': 3}
    joint = ImageModel(grid, psf, lens, LightModel(['GAUSSIAN', 'GAUSSIAN']), light,
                       kwargs_numerics=numerics, source_redshift_list=source_redshifts)
    parameters = [{'theta_E': 0.2}]
    lens_light = [{'amp': 0.3, 'sigma': 0.15}]
    image = joint.image(parameters, sources, lens_light)
    expected = joint.lens_surface_brightness(lens_light)
    for redshift, source in zip(source_redshifts, sources):
        renderer = ImageModel(grid, psf, lens, light, LightModel([]), kwargs_numerics=numerics,
                              source_redshift_list=[redshift])
        expected += renderer.image(parameters, [source], [])
    np.testing.assert_allclose(image, expected, rtol=1e-14, atol=1e-15)
    foreground = ImageModel(grid, psf, lens, light, LightModel([]), kwargs_numerics=numerics,
                            source_redshift_list=[0.2]).image(parameters, sources[:1], [])
    unlensed = ImageModel(grid, psf, LensModel([]), light, LightModel([]),
                          kwargs_numerics=numerics).image([], sources[:1], [])
    np.testing.assert_array_equal(foreground, unlensed)


@pytest.mark.parametrize('redshifts', [[], [0.0], [np.nan], [np.inf], [-1.0]])
def test_multiple_source_renderer_validates_redshifts(redshifts):
    from astropy.cosmology import Planck18

    geometry = make_grid_with_coordtransform(11, 0.1)
    grid = PixelGrid(11, 11, geometry[2], geometry[3], geometry[6])
    lens = LensModel([], multi_plane=True, lens_redshift_list=[], z_source=2.0, cosmo=Planck18)
    with pytest.raises(ValueError, match='source redshift|Source redshifts'):
        ImageModel(grid, PSF(), lens, LightModel(['GAUSSIAN']), LightModel([]),
                   source_redshift_list=redshifts)


def test_multiple_source_example_uses_native_scene_and_saves_reproducible_outputs(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    import runpy
    from unittest.mock import Mock
    from tdpy.paths import local_second_timestamp
    from tdpy.verbosity import print

    example = runpy.run_path(Path(__file__).parents[1] / 'examples' / 'multiple_source_planes.py')
    namespace = example['run_example'].__globals__
    assert namespace['local_second_timestamp'] is local_second_timestamp
    timestamp = Mock(return_value='20261128_123456')
    monkeypatch.setitem(namespace, 'local_second_timestamp', timestamp)
    images, extent, inputs = example['build_scene']()
    np.testing.assert_allclose(images[2], images[0] + images[1], rtol=1e-14, atol=1e-15)
    assert np.isfinite(images).all() and np.all(images >= 0.0)
    assert all(image.max() > 0.0 for image in images)
    assert inputs['simulated'] and inputs['source_redshifts'] == [0.5, 1.5]
    outputs = example['run_example'](tmp_path)
    timestamp.assert_called_once_with()
    assert outputs['figure'].is_file()
    assert outputs['figure'].name == 'chalcedon_multiple_source_planes_20261128_123456.png'
    assert outputs['data'].name == 'multiple_source_planes_20261128_123456.npz'
    assert outputs['bokeh'].name == 'chalcedon_multiple_source_planes_20261128_123456.html'
    with np.load(outputs['data'], allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['images'], images)
        np.testing.assert_array_equal(saved['extent'], extent)
        assert json.loads(str(saved['inputs'])) == inputs
    try:
        import bokeh
    except ImportError:
        pass
    else:
        assert 'Combined image' in outputs['bokeh'].read_text(encoding='utf-8')
    print(f"Reading from {outputs['data']}...")
    saved_data = outputs['data'].read_bytes()
    with pytest.raises(FileExistsError):
        example['run_example'](tmp_path)
    print(f"Reading from {outputs['data']}...")
    assert outputs['data'].read_bytes() == saved_data
    assert timestamp.call_count == 2


@pytest.mark.parametrize('kind', ['multiple', 'halo'])
def test_source_plane_examples_separate_dark_and_white_outputs(tmp_path, monkeypatch, kind):
    from pathlib import Path
    import runpy
    from PIL import Image

    example = runpy.run_path(Path(__file__).parents[1] / 'examples' / 'multiple_source_planes.py')
    runner = example['run_example' if kind == 'multiple' else 'run_halo_redshift_comparison']
    namespace = runner.__globals__
    monkeypatch.setitem(namespace, 'local_second_timestamp', lambda: '20261129_120000')
    monkeypatch.setitem(namespace, 'utc_microsecond_timestamp', lambda: '20261129_120000_000001')
    if kind == 'halo':
        truth = np.ones((2, 4, 4))
        fitted = truth * 0.9
        monkeypatch.setitem(namespace, 'compare_halo_redshifts', lambda: (
            truth, truth, fitted, (-1, 1, -1, 1),
            {'source_redshifts': [0.5, 1.5], 'fractional_l2_after': [0.1, 0.1]},
        ))
    white = runner(tmp_path)
    original = white['figure'].read_bytes()
    dark = runner(tmp_path, typevisuback='dark')
    assert 'darktheme' not in white['figure'].stem.split('_')
    assert 'darktheme' in dark['figure'].stem.split('_')
    assert white['figure'].read_bytes() == original
    assert white['data'] != dark['data'] and white['data'].is_file() and dark['data'].is_file()
    if kind == 'multiple':
        assert 'darktheme' in dark['bokeh'].stem.split('_')
    with Image.open(dark['figure']) as image:
        assert image.convert('RGB').getpixel((0, 0)) == (0, 0, 0)
    with pytest.raises(FileExistsError):
        runner(tmp_path, typevisuback='dark')


def test_halo_redshift_comparison_fits_far_source_and_holds_near_source_fixed(tmp_path):
    import hashlib
    import json
    from pathlib import Path
    import runpy
    from unittest.mock import Mock
    from tdpy.paths import utc_microsecond_timestamp
    from tdpy.serialization import file_sha256
    from tdpy.verbosity import print

    example = runpy.run_path(Path(__file__).parents[1] / 'examples' / 'multiple_source_planes.py')
    namespace = example['run_halo_redshift_comparison'].__globals__
    assert namespace['file_sha256'] is file_sha256
    shared_hash = Mock(wraps=file_sha256)
    namespace['file_sha256'] = shared_hash
    assert namespace['utc_microsecond_timestamp'] is utc_microsecond_timestamp
    shared_time = Mock(return_value='20261124_120102_000003')
    namespace['utc_microsecond_timestamp'] = shared_time
    truth, before, fitted, extent, metadata = example['compare_halo_redshifts']()
    assert truth.shape == before.shape == fitted.shape == (2, 101, 101)
    assert np.isfinite(fitted).all() and np.all(fitted >= 0)
    assert metadata['fractional_l2_after'][1] < metadata['fractional_l2_before'][1]
    assert metadata['fractional_l2_after'][0] > metadata['fractional_l2_after'][1]
    assert len(metadata['fit_active_bounds']) == 4
    assert metadata['fitted_source_redshift'] == 1.5
    assert metadata['held_out_source_redshift'] == 0.5
    assert metadata['source_light_and_macro_lens_fixed']
    for source_index in range(2):
        expected = np.linalg.norm(fitted[source_index] - truth[source_index]) / np.linalg.norm(truth[source_index])
        assert metadata['fractional_l2_after'][source_index] == pytest.approx(expected)
    example['run_halo_redshift_comparison'].__globals__['compare_halo_redshifts'] = (
        lambda: (truth, before, fitted, extent, metadata))
    outputs = example['run_halo_redshift_comparison'](tmp_path)
    assert shared_hash.call_count == 2
    assert all(call.args == (Path(namespace['__file__']),)
               and call.kwargs == {'display_path': Path(namespace['__file__']).name}
               for call in shared_hash.call_args_list)
    shared_time.assert_called_once_with()
    assert all('20261124_120102_000003' in path.name for path in outputs.values())
    assert outputs['figure'].name.startswith('chalcedon_halo_redshift_comparison_')
    assert outputs['data'].name.startswith('halo_redshift_comparison_')
    with np.load(outputs['data'], allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['truth'], truth)
        np.testing.assert_array_equal(saved['before'], before)
        np.testing.assert_array_equal(saved['fitted'], fitted)
        np.testing.assert_array_equal(saved['residual'], fitted - truth)
        assert json.loads(str(saved['inputs']))['comparison_is_noiseless']
        print(f"Reading from {namespace['__file__']}...")
        assert json.loads(str(saved['inputs']))['source_sha256'] == hashlib.sha256(Path(namespace['__file__']).read_bytes()).hexdigest()
    assert outputs['figure'].stat().st_size > 1000


def test_halo_comparison_rejects_source_changes_before_writing(tmp_path):
    from pathlib import Path
    import runpy
    from unittest.mock import Mock
    from tdpy.serialization import file_sha256

    example = runpy.run_path(Path(__file__).parents[1] / 'examples' / 'multiple_source_planes.py')
    namespace = example['run_halo_redshift_comparison'].__globals__
    assert namespace['file_sha256'] is file_sha256
    shared_hash = Mock(side_effect=['before', 'after'])
    namespace['file_sha256'] = shared_hash
    namespace['compare_halo_redshifts'] = Mock(return_value=(None, None, None, None, None))
    with pytest.raises(RuntimeError, match='source changed'):
        example['run_halo_redshift_comparison'](tmp_path)
    assert shared_hash.call_count == 2
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('normalize', [False, True])
@pytest.mark.parametrize('factor', [1, 2])
@pytest.mark.parametrize('sampling_factor', [1, 2, 3])
def test_pixel_psf_reuses_sum_normalization(dtype, normalize, factor, sampling_factor, monkeypatch):
    from unittest.mock import Mock
    import chalcedon.imaging as imaging
    from tdpy.statistics import normalize_by_sum

    kernel = (np.arange(36, dtype=dtype).reshape(6, 6) + 1) / 37
    original = kernel.copy()
    image = np.arange(63, dtype=dtype).reshape(7, 9)
    original_image = image.copy()
    options = dict(kernel_point_source=kernel, kernel_point_source_normalisation=normalize,
                   point_source_supersampling_factor=factor)
    monkeypatch.setattr(imaging, 'normalize_by_sum', lambda values: values / values.sum())
    reference = imaging.PSF('PIXEL', **options)
    expected = reference.convolve(image, 0.1, sampling_factor=sampling_factor)

    shared = Mock(wraps=normalize_by_sum)
    monkeypatch.setattr(imaging, 'normalize_by_sum', shared)
    actual = imaging.PSF('PIXEL', **options)
    result = actual.convolve(image, 0.1, sampling_factor=sampling_factor)

    np.testing.assert_array_equal(actual.input_kernel, reference.input_kernel)
    np.testing.assert_array_equal(actual.kernel_point_source, reference.kernel_point_source)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(kernel, original)
    np.testing.assert_array_equal(image, original_image)
    assert result.dtype == expected.dtype
    assert shared.call_count == int(normalize) + 1 + int(sampling_factor != factor)


@pytest.mark.parametrize('kernel', [
    np.ma.array([[1., 100.], [1., 1.]], mask=[[False, True], [False, False]]),
    np.array([[1. + 0j, 2.], [3., 4.]]),
    np.array([[1. + 2j, 2.], [3., 4.]]),
])
def test_pixel_psf_rejects_masked_or_complex_kernels(kernel):
    original = kernel.copy()
    with pytest.raises(ValueError, match='unmasked real'):
        PSF('PIXEL', kernel_point_source=kernel)
    np.testing.assert_array_equal(kernel, original)
    np.testing.assert_array_equal(np.ma.getmaskarray(kernel), np.ma.getmaskarray(original))


def test_pixel_psf_accepts_fully_unmasked_kernel():
    values = np.array([[1., 2.], [3., 4.]])
    kernel = np.ma.array(values, mask=False)
    actual = PSF('PIXEL', kernel_point_source=kernel)
    expected = PSF('PIXEL', kernel_point_source=values)
    np.testing.assert_array_equal(actual.input_kernel, expected.input_kernel)
    np.testing.assert_array_equal(actual.kernel_point_source, expected.kernel_point_source)
    np.testing.assert_array_equal(kernel.data, values)
    assert not np.ma.is_masked(kernel)


def test_pixel_psf_rejects_resampling_that_erases_the_kernel():
    kernel = np.zeros((3, 3))
    kernel[1, 1] = 1.
    original = kernel.copy()
    with np.errstate(all='raise'):
        with pytest.raises(ValueError, match='Resampled PSF kernel'):
            PSF('PIXEL', kernel_point_source=kernel, point_source_supersampling_factor=3)
    np.testing.assert_array_equal(kernel, original)


def test_pixel_psf_rejects_erased_kernel_at_convolution():
    kernel = np.zeros((11, 11))
    kernel[0, 5] = 1.
    psf = PSF('PIXEL', kernel_point_source=kernel, point_source_supersampling_factor=4)
    image = np.zeros((9, 9))
    image[4, 4] = 1.
    original = image.copy()
    with np.errstate(all='raise'):
        with pytest.raises(ValueError, match='Resampled PSF kernel'):
            psf.convolve(image, 0.1, sampling_factor=2)
    np.testing.assert_array_equal(image, original)
    assert np.isfinite(psf.kernel_point_source).all()


def test_native_pixel_coordinates_roundtrip_and_psf_conserves_flux():
    geometry = make_grid_with_coordtransform(51, 0.1)
    grid = PixelGrid(51, 51, geometry[2], geometry[3], geometry[6])
    angles = grid.map_pix2coord([4.0, 20.0], [10.0, 30.0])
    np.testing.assert_allclose(grid.map_coord2pix(*angles), [[4.0, 20.0], [10.0, 30.0]])
    image = np.zeros((51, 51))
    image[25, 25] = 3.0
    convolved = PSF('PIXEL', kernel_point_source=np.ones((3, 3))).convolve(image, 0.1)
    assert convolved.sum() == pytest.approx(3.0)


def test_native_point_source_and_supersampled_flux_are_normalized():
    from chalcedon import PointSource

    geometry = make_grid_with_coordtransform(51, 0.1)
    grid = PixelGrid(51, 51, geometry[2], geometry[3], geometry[6])
    mass = LensModel([])
    renderer = ImageModel(grid, PSF('PIXEL', kernel_point_source=np.ones((3, 3))),
                          mass, LightModel([]), LightModel([]),
                          point_source_class=PointSource(['UNLENSED'], mass))
    image = renderer.image([], [], [], kwargs_ps=[{'ra_image': [0.03], 'dec_image': [-0.02], 'point_amp': [7.0]}])

    assert image.sum() == pytest.approx(7.0)


def test_native_sis_critical_curve_and_caustic_have_expected_geometry():
    from chalcedon import LensModelExtensions

    critical_x, critical_y, source_x, source_y = LensModelExtensions(LensModel(['SIS'])).critical_curve_caustics(
        [{'theta_E': 1.0}], compute_window=4.0, grid_scale=0.04,
    )

    main_curve = np.argmax([len(values) for values in critical_x])
    np.testing.assert_allclose(np.hypot(critical_x[main_curve], critical_y[main_curve]), 1.0, atol=0.002)
    np.testing.assert_allclose(np.hypot(source_x[main_curve], source_y[main_curve]), 0.0, atol=0.002)


@pytest.mark.parametrize("fwhm, pixel_scale", [(0.2, 0.05), (0.27, 0.1)])
def test_gaussian_psf_preserves_original_angular_to_pixel_width(fwhm, pixel_scale):
    from scipy.ndimage import gaussian_filter

    image = np.arange(63, dtype=float).reshape(7, 9)
    sigma = fwhm / (np.sqrt(8.0 * np.log(2.0)) * pixel_scale)  # [pixel]
    expected = gaussian_filter(image, sigma, mode='constant')
    actual = PSF('GAUSSIAN', fwhm=fwhm).convolve(image, pixel_scale)
    np.testing.assert_allclose(actual, expected, rtol=1e-14)


def test_native_oversampling_preserves_gaussian_count_rate_and_psf_throughput():
    light = LightModel(['GAUSSIAN'])
    parameters = [{'amp': 3.0, 'sigma': 0.2}]
    fluxes = []
    for factor in (1, 3, 5):
        geometry = make_grid_with_coordtransform(51, 0.1)
        grid = PixelGrid(51, 51, geometry[2], geometry[3], geometry[6])
        image = ImageModel(grid, PSF('GAUSSIAN', fwhm=0.2), LensModel([]), light, LightModel([]),
                           kwargs_numerics={'supersampling_factor': factor}).image([], parameters, [], lens_light_add=False)
        fluxes.append(image.sum())
    np.testing.assert_allclose(fluxes, 3.0, rtol=1e-8)
    impulse = np.zeros((51, 51))
    impulse[25, 25] = 1.0
    psf = PSF('PIXEL', kernel_point_source=np.full((3, 3), 0.8 / 9.0),
              kernel_point_source_normalisation=False)
    assert psf.convolve(impulse, 0.1).sum() == pytest.approx(0.8)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('model', ['GAUSSIAN', 'GAUSSIAN_ELLIPSE', 'SHAPELETS'])
def test_source_profiles_reuse_gaussian_peak_exactly(dtype, model, monkeypatch):
    from unittest.mock import Mock
    import chalcedon.imaging as imaging
    from tdpy.numerics import gaussian_peak_profile

    xpos = np.array([[-.7, 0., .9], [.3, -.2, .4]], dtype=dtype)
    ypos = np.array([[.4, -.1, .2], [-.8, .6, 0.]], dtype=dtype)
    original_x, original_y = xpos.copy(), ypos.copy()
    parameters = {'amp': 2.3, 'sigma': .35, 'center_x': .1, 'center_y': -.2, 'e1': .1, 'e2': -.15}
    if model == 'SHAPELETS':
        parameters = {'amp': [1., .2, -.3, .4, -.5, .6], 'beta': .35, 'n_max': 2,
                      'center_x': .1, 'center_y': -.2}
    light = LightModel([model])
    assert imaging.gaussian_peak_profile is gaussian_peak_profile
    monkeypatch.setattr(imaging, 'gaussian_peak_profile',
                        lambda values, center, width: np.exp(-0.5 * (values / width)**2))
    expected = light.surface_brightness(xpos, ypos, [parameters])
    shared = Mock(wraps=gaussian_peak_profile)
    monkeypatch.setattr(imaging, 'gaussian_peak_profile', shared)
    actual = light.surface_brightness(xpos, ypos, [parameters])
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(xpos, original_x)
    np.testing.assert_array_equal(ypos, original_y)
    assert shared.call_count == (12 if model == 'SHAPELETS' else 1)
    assert all(call.args[1] == 0 for call in shared.call_args_list)


def test_source_profiles_use_tdpy_gaussian():
    import subprocess
    import sys

    code = '''
import numpy as np
import tdpy.numerics
import tdpy.util
assert callable(tdpy.numerics.gaussian_peak_profile)
from chalcedon import LightModel
import chalcedon.imaging as imaging
x = np.array([-.5, 0., .5], dtype=np.float32)
y = np.array([.25, 0., -.25], dtype=np.float32)
sigma = .4
fallback = imaging.gaussian_peak_profile
imaging.gaussian_peak_profile = lambda values, center, width: np.exp(-0.5 * (values / width)**2)
light = LightModel(['GAUSSIAN'])
expected = light.surface_brightness(x, y, [{'sigma': sigma}])
imaging.gaussian_peak_profile = fallback
actual = light.surface_brightness(x, y, [{'sigma': sigma}])
np.testing.assert_array_equal(actual, expected)
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_native_shapelet_coefficients_preserve_serialized_order_and_normalization():
    x = np.array([0.2, 0.4, 0.8, 1.2])  # [arcsec]
    y = np.array([0.1, -0.2, 0.3, 0.8])  # [arcsec]
    parameters = {'beta': 0.3, 'n_max': 2, 'amp': [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]}
    actual = LightModel(['SHAPELETS']).surface_brightness(x, y, [parameters])
    expected = [0.40291315419633306, 0.35021066999532496, 0.03686407957914564, 0.00003058341935266707]
    np.testing.assert_allclose(actual, expected, rtol=1e-12)