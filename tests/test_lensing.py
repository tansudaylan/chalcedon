import numpy as np
import pytest

import chalcedon


def test_singular_isothermal_sphere_deflection_has_constant_magnitude():
    xposgrid = np.array([0.3, -1.2, 2.5, 0.0])
    yposgrid = np.array([0.4, 0.5, -0.1, -3.0])

    defl = chalcedon.retr_deflsie(xposgrid, yposgrid, 0., 0., 1.2)

    np.testing.assert_allclose(np.linalg.norm(defl, axis=1), 1.2)
    np.testing.assert_allclose(defl[:, 0] / defl[:, 1], xposgrid / yposgrid)


def test_nearly_round_ellipsoid_approaches_the_sphere_and_rotates_with_the_position_angle():
    xposgrid = np.array([0.7, -0.4, 1.3])
    yposgrid = np.array([0.2, 0.9, -1.1])

    deflsphe = chalcedon.retr_deflsie(xposgrid, yposgrid, 0., 0., 1., 0.)
    defliell = chalcedon.retr_deflsie(xposgrid, yposgrid, 0., 0., 1., 1e-4, 0.8)
    np.testing.assert_allclose(defliell, deflsphe, atol=1e-3)

    # rotating the lens and the grid together rotates the deflection vectors
    angl = 0.6  # [rad]
    rota = np.array([[np.cos(angl), -np.sin(angl)], [np.sin(angl), np.cos(angl)]])
    xposrota, yposrota = rota @ np.vstack((xposgrid, yposgrid))
    deflbase = chalcedon.retr_deflsie(xposgrid, yposgrid, 0., 0., 1., 0.3, 0.)
    deflrota = chalcedon.retr_deflsie(xposrota, yposrota, 0., 0., 1., 0.3, -angl)
    np.testing.assert_allclose(deflrota, (rota @ deflbase.T).T, atol=1e-12)


def test_isothermal_convergence_equals_half_the_einstein_radius_over_radius():
    numbside = 201
    sizepixl = 0.02  # [arcsec]
    coordinate = (np.arange(numbside) - numbside // 2) * sizepixl
    xposgrid, yposgrid = np.meshgrid(coordinate, coordinate, indexing='ij')
    defl = chalcedon.retr_deflsie(xposgrid.ravel(), yposgrid.ravel(), 0., 0., 1.).reshape(numbside, numbside, 2)

    conv = chalcedon.retr_convfromdefl(defl, sizepixl)
    radi = np.sqrt(xposgrid**2 + yposgrid**2)
    indxring = (radi > 0.5) & (radi < 1.5)

    np.testing.assert_allclose(conv[indxring], 0.5 / radi[indxring], rtol=0.02)


def test_truncated_nfw_approaches_the_untruncated_profile_for_distant_cutoffs():
    angl = np.array([0.1, 0.5, 1., 2., 4.])

    defltrun = chalcedon.retr_deflcutf(angl, 1., 1., 1e4)
    deflasym = chalcedon.retr_deflcutf(angl, 1., 1., None, asym=True)

    np.testing.assert_allclose(defltrun, deflasym, rtol=1e-2)


def test_subhalo_deflection_points_radially_with_the_profile_magnitude():
    xposgrid = np.array([1.1, 0.2, -0.5])
    yposgrid = np.array([0.3, -0.7, 0.4])

    defl = chalcedon.retr_deflsubh(xposgrid, yposgrid, 0.1, 0.1, 0.02, 0.5, 5.)
    radi = np.hypot(xposgrid - 0.1, yposgrid - 0.1)

    np.testing.assert_allclose(np.linalg.norm(defl, axis=1), chalcedon.retr_deflcutf(radi, 0.02, 0.5, 5.))
    offs = np.vstack((xposgrid - 0.1, yposgrid - 0.1)).T
    np.testing.assert_allclose(defl[:, 0] * offs[:, 1] - defl[:, 1] * offs[:, 0], 0., atol=1e-15)


def test_dictionary_deflection_sums_host_subhalos_and_shear():
    xposgrid = np.linspace(-1., 1., 7)
    yposgrid = np.linspace(1., -1., 7)
    indxpixl = np.arange(7)
    dictchalinpt = {
        'xposhost': 0.1, 'yposhost': -0.1, 'beinhost': 1., 'ellphost': 0.2, 'anglhost': 0.4,
        'xpossubh': np.array([0.5]), 'ypossubh': np.array([0.2]), 'defssubh': np.array([0.01]),
        'ascasubh': np.array([0.3]), 'acutsubh': np.array([3.]), 'sherextr': 0.05, 'sangextr': 0.3,
    }

    dictchaloutp = chalcedon.retr_defl(xposgrid, yposgrid, indxpixl, dictchalinpt)

    expected = chalcedon.retr_deflsie(xposgrid, yposgrid, 0.1, -0.1, 1., 0.2, 0.4) + \
        chalcedon.retr_deflsubh(xposgrid, yposgrid, 0.5, 0.2, 0.01, 0.3, 3.) + \
        chalcedon.retr_deflextr(xposgrid, yposgrid, 0.05, 0.3)
    np.testing.assert_allclose(dictchaloutp['defltotl'], expected)
    np.testing.assert_allclose(
        chalcedon.retr_defl(xposgrid, yposgrid, indxpixl, 0.5, 0.2, 0.01, asca=0.3, acut=3.),
        dictchaloutp['deflsubh'],
    )


def test_point_and_plummer_lenses():
    assert chalcedon.retr_magnpntslens(1.) == pytest.approx(3. / np.sqrt(5.))

    defl = chalcedon.retr_deflplum(np.array([100.]), np.array([0.]), 0., 0., 1., 0.03)
    np.testing.assert_allclose(defl[0], [1. / 100., 0.], rtol=1e-6)


def test_point_lens_magnification_stays_finite_at_extreme_separations():
    separation = np.array([1e-308, -1e-308, 1.0, -1.0, 1e154, -1e154, 1e308, -1e308])
    original = separation.copy()
    with np.errstate(over='raise', divide='raise', invalid='raise'):
        magnification = chalcedon.retr_magnpntslens(separation)
    assert np.isfinite(magnification).all()
    np.testing.assert_allclose(magnification[:2], [1e308, -1e308], rtol=1e-15)
    np.testing.assert_allclose(magnification[2:4], [3 / np.sqrt(5), -3 / np.sqrt(5)])
    np.testing.assert_array_equal(magnification[4:], [1., -1., 1., -1.])
    np.testing.assert_array_equal(separation, original)


def test_point_lens_magnification_agrees_with_original_formula_on_finite_range():
    separation = np.concatenate((-np.logspace(-100, 100, 401), np.logspace(-100, 100, 401)))
    expected = (separation**2 + 2.0) / (separation * np.sqrt(separation**2 + 4.0))
    np.testing.assert_allclose(chalcedon.retr_magnpntslens(separation), expected, rtol=5e-16)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scalar', [False, True])
def test_self_lensing_orbit_uses_julian_year(dtype, scalar, monkeypatch):
    from unittest.mock import Mock
    import chalcedon.main as lensing
    from tdpy.astro import days_per_julian_year

    periods = np.array([3., 40., 365.25], dtype=dtype)  # [day]
    if scalar:
        periods = periods[1]
    original = periods.copy()
    expected_axis = (periods / 365.25)**(2. / 3.) * (0.4 + 1.)**(1. / 3.)
    expected = 0.04273 * np.sqrt(0.4 * expected_axis)
    assert lensing.days_per_julian_year is days_per_julian_year
    shared = Mock(wraps=days_per_julian_year)
    monkeypatch.setattr(lensing, 'days_per_julian_year', shared)
    actual = chalcedon.retr_radieinssbin(periods, 0.4, 1.)
    np.testing.assert_array_equal(actual, expected)
    assert type(actual) is type(expected)
    assert np.asarray(actual).dtype == np.asarray(expected).dtype
    np.testing.assert_array_equal(periods, original)
    shared.assert_called_once_with()


def test_self_lensing_julian_year_uses_tdpy():
    import subprocess
    import sys

    code = '''
import numpy as np
import tdpy.astro
import tdpy.util
assert callable(tdpy.astro.days_per_julian_year)
import chalcedon
period = np.array([3., 40., 365.25], dtype=np.float32)
expected = .04273 * np.sqrt(.4 * ((period / 365.25)**(2. / 3.) * (1.4)**(1. / 3.)))
actual = chalcedon.retr_radieinssbin(period, .4, 1.)
np.testing.assert_array_equal(actual, expected)
assert actual.dtype == expected.dtype
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('kind', ['array', 'scalar', 'masked', 'quantity'])
def test_einstein_radius_reuses_rounded_light_speed(dtype, kind, monkeypatch):
    from unittest.mock import Mock
    from astropy import units as units
    import chalcedon.main as lensing
    from tdpy.astro import rounded_light_speed_m_s

    dispersion = np.array([0., 120., 200., np.nan, np.inf], dtype=dtype)  # [km / s]
    if kind == 'scalar':
        dispersion = dispersion[1]
    elif kind == 'masked':
        dispersion = np.ma.array(dispersion, mask=[False, True, False, False, False])
    elif kind == 'quantity':
        dispersion = dispersion * units.km / units.s
    original = dispersion.copy()
    with np.errstate(invalid='ignore'):
        expected = 4 * np.pi * (dispersion / 3e5)**2 * (180. / np.pi * 3600.)
        assert lensing.rounded_light_speed_m_s is rounded_light_speed_m_s
        shared = Mock(wraps=rounded_light_speed_m_s)
        monkeypatch.setattr(lensing, 'rounded_light_speed_m_s', shared)
        actual = chalcedon.retr_radieins_inft(dispersion)
    np.testing.assert_array_equal(actual, expected)
    assert type(actual) is type(expected)
    assert np.asarray(actual).dtype == np.asarray(expected).dtype
    np.testing.assert_array_equal(dispersion, original)
    shared.assert_called_once_with()


def test_einstein_radius_uses_tdpy_light_speed():
    import subprocess
    import sys

    code = '''
import numpy as np
import tdpy.astro
import tdpy.util
assert callable(tdpy.astro.rounded_light_speed_m_s)
import chalcedon
dispersion = np.array([0., 120., 200.], dtype=np.float32)
expected = 4 * np.pi * (dispersion / 3e5)**2 * (180. / np.pi * 3600.)
actual = chalcedon.retr_radieins_inft(dispersion)
np.testing.assert_array_equal(actual, expected)
assert actual.dtype == expected.dtype
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_cosmological_einstein_radius_uses_shared_mass_normalization(dtype, monkeypatch):
    from unittest.mock import Mock
    import chalcedon.main as lensing

    mass = np.array([0., 1e10, 1e11, 1e12], dtype=dtype)  # [M_sun]
    original = mass.copy()
    expected = np.sqrt(mass / 10**11.09 * 0.6 / 0.7 / 1.4)
    assert lensing.einstein_mass_normalization() == 10**11.09
    assert type(lensing.einstein_mass_normalization()) is float
    shared = Mock(wraps=lensing.einstein_mass_normalization)
    monkeypatch.setattr(lensing, 'einstein_mass_normalization', shared)
    actual = chalcedon.retr_angleinscosm(mass, .6, .7, 1.4)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(mass, original)
    shared.assert_called_once_with()


def test_einstein_radius_and_truncated_mass_scalings():
    # one solar mass at one AU has an Einstein radius of about 0.043 solar radii
    assert chalcedon.retr_radieinsfromsmax(1., 1.) == pytest.approx(0.0427, rel=1e-2)
    assert chalcedon.retr_radieinssbin(365.25, 1., 0.) == pytest.approx(chalcedon.retr_radieinsfromsmax(1., 1.))

    assert chalcedon.retr_mcut(2., 0.5, 0.5 * 3., 1e3, 4.) == pytest.approx(
        2. * np.pi * 1e3**2 * 4. * 0.5 * chalcedon.retr_mcutfrommscl(3.))
    with pytest.raises(ValueError):
        chalcedon.retr_mcutfrommscl(0.)

    assert chalcedon.retr_adislenssour(1., 2., 0.5, 1.) == pytest.approx(2. - 1.5 / 2.)


def test_truncation_mass_normalization_at_unit_ratio():
    assert chalcedon.retr_mcutfrommscl(1.0) == pytest.approx(np.pi / 4.0 - 0.5)


def test_truncation_mass_increases_with_radius_ratio():
    radius_ratio = np.logspace(-2.0, 2.0, 200)
    mass_ratio = chalcedon.retr_mcutfrommscl(radius_ratio)

    assert np.isfinite(mass_ratio).all()
    assert np.all(np.diff(mass_ratio) > 0)


def test_truncation_mass_preserves_extreme_finite_ratios():
    import decimal
    import math

    small_boundary = np.sqrt(np.finfo(float).tiny)
    large_boundary = np.sqrt(np.sqrt(np.finfo(float).max))
    values = np.array([
        1e-160, 1e-155, np.nextafter(small_boundary, 0.), small_boundary,
        np.nextafter(small_boundary, np.inf), 1e-100, 1., 1e60,
        np.nextafter(large_boundary, 0.), large_boundary, np.nextafter(large_boundary, np.inf),
        1e78, 1e100, 1e155, 1e300,
    ])
    original = values.copy()
    with decimal.localcontext() as context:
        context.prec = 100
        pi = decimal.Decimal('3.1415926535897932384626433832795028841971693993751')
        references = []
        for value in values:
            ratio = decimal.Decimal.from_float(value)
            squared = ratio * ratio
            mass = squared / (squared + 1)**2 * (
                (squared - 1) * ratio.ln() + pi * ratio - (squared + 1)
            )
            references.append(float(mass))
    with np.errstate(all='raise'):
        actual = chalcedon.retr_mcutfrommscl(values)
        scalar = chalcedon.retr_mcutfrommscl(1e100)
    for measured, expected in zip(actual, references):
        assert measured == pytest.approx(expected, rel=2e-13, abs=2 * math.ulp(expected))
    assert scalar == actual[np.flatnonzero(values == 1e100)[0]]
    assert np.isfinite(actual).all() and (actual > 0).all()
    assert np.all(np.diff(actual) >= 0)
    np.testing.assert_array_equal(values, original)


def test_truncation_mass_at_float_endpoints():
    import math

    values = np.array([np.nextafter(0., 1.), np.finfo(float).max])
    with np.errstate(all='raise'):
        result = chalcedon.retr_mcutfrommscl(values)
    assert result[0] == 0.0
    assert result[1] == math.log(values[1]) - 1.0


@pytest.mark.parametrize("radius_ratio", [0.0, -1.0])
def test_truncation_mass_rejects_nonpositive_ratio(radius_ratio):
    with pytest.raises(ValueError, match="positive"):
        chalcedon.retr_mcutfrommscl(radius_ratio)


@pytest.mark.parametrize("radius_ratio", [
    np.nan, np.inf, -np.inf,
    np.array([1.0, np.nan]), np.array([1.0, np.inf]),
    np.array([1.0 + 0j]), np.array([1.0 + 2j]),
    np.ma.array([1.0, 3.0], mask=[True, False]),
    np.ma.array(1.0, mask=True),
    [np.ma.masked, 1.0], [np.ma.array([1.0, 3.0], mask=[True, False])],
    np.array([1.0 + 0j], dtype=object), np.array([np.ma.masked, 1.0], dtype=object),
])
def test_truncation_mass_rejects_missing_complex_and_nonfinite_ratios(radius_ratio):
    with pytest.raises(ValueError):
        chalcedon.retr_mcutfrommscl(radius_ratio)


@pytest.mark.parametrize("radius_ratio", [
    [0.1, 1.0, 3.0], (0.1, 1.0, 3.0), np.array([0.1, 1.0, 3.0]),
    np.ma.array([0.1, 1.0, 3.0], mask=False),
    np.array([0.1, 1.0, 3.0], dtype=object), [[0.1, 1.0, 3.0]],
])
def test_truncation_mass_preserves_valid_ratio_formula(radius_ratio):
    original = np.asanyarray(radius_ratio).copy()
    values = np.asarray(radius_ratio, dtype=float)
    expected = values**2 / (values**2 + 1.)**2 * (
        (values**2 - 1.) * np.log(values) + values * np.pi - (values**2 + 1.)
    )
    np.testing.assert_array_equal(chalcedon.retr_mcutfrommscl(radius_ratio), expected)
    np.testing.assert_array_equal(np.asanyarray(radius_ratio), original)
    np.testing.assert_array_equal(np.ma.getmaskarray(radius_ratio), np.ma.getmaskarray(original))


@pytest.mark.parametrize("parameter", [
    "period_days", "source_radius_solar", "source_mass_solar", "lens_mass_solar", "impact_parameter",
])
@pytest.mark.parametrize("value", [np.nan, np.inf, np.ma.array(0.6, mask=True), 0.6 + 0j])
def test_self_lensing_rejects_invalid_parameters_before_grid(monkeypatch, parameter, value):
    def unexpected_grid(*args, **kwargs):
        pytest.fail("Invalid self-lensing parameters reached stellar-grid construction")

    monkeypatch.setattr("tdpy.exoplanet.quadratic_limb_darkened_stellar_grid", unexpected_grid)
    arguments = dict(
        period_days=30.0,  # [day]
        source_radius_solar=1.0,  # [R_Sun]
        source_mass_solar=1.0,  # [M_Sun]
        lens_mass_solar=0.6,  # [M_Sun]
        impact_parameter=0.2,
        grid_size=101,
    )
    arguments[parameter] = value
    with pytest.raises(ValueError, match="finite|unmasked real"):
        chalcedon.evaluate_self_lensing_model(np.array([-0.1, 0.0, 0.1]), **arguments)  # [day]


@pytest.mark.parametrize("time_days", [
    np.ma.array([-0.1, 0.0, 0.1], mask=[False, True, False]),
    np.array([-0.1, 0.0, 0.1], dtype=complex),
    np.array([-0.1, 0.0 + 0.05j, 0.1]),
])
def test_self_lensing_rejects_masked_or_complex_times_before_grid(monkeypatch, time_days):
    def unexpected_grid(*args, **kwargs):
        pytest.fail("Invalid self-lensing times reached stellar-grid construction")

    monkeypatch.setattr("tdpy.exoplanet.quadratic_limb_darkened_stellar_grid", unexpected_grid)
    original = time_days.copy()
    with pytest.raises(ValueError, match="unmasked real"):
        chalcedon.evaluate_self_lensing_model(
            time_days, period_days=30.0, source_radius_solar=1.0,
            source_mass_solar=1.0, lens_mass_solar=0.6, grid_size=101,
        )
    np.testing.assert_array_equal(np.ma.getdata(time_days), np.ma.getdata(original))
    np.testing.assert_array_equal(np.ma.getmaskarray(time_days), np.ma.getmaskarray(original))


@pytest.mark.parametrize("container", [list, tuple, np.asarray, np.ma.array])
def test_self_lensing_preserves_real_time_containers(container):
    reference_times = np.array([-0.1, 0.0, 0.1])  # [day]
    time_days = container(reference_times)
    arguments = dict(
        period_days=30.0,  # [day]
        source_radius_solar=1.0,  # [R_Sun]
        source_mass_solar=1.0,  # [M_Sun]
        lens_mass_solar=0.6,  # [M_Sun]
        impact_parameter=0.2,
        grid_size=101,
    )
    expected = chalcedon.evaluate_self_lensing_model(reference_times, **arguments)
    actual = chalcedon.evaluate_self_lensing_model(time_days, **arguments)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(time_days, reference_times)
    assert not np.ma.is_masked(time_days)


@pytest.mark.parametrize('lens_mass_solar', [0.2, 0.6])
def test_self_lensing_reuses_kepler_kernel_without_changing_flux(lens_mass_solar, monkeypatch):
    import importlib
    from unittest.mock import Mock
    from tdpy.exoplanet import semimajor_axis_from_gravitational_parameter, unwrapped_orbital_angle

    module = importlib.import_module('chalcedon.main')
    assert module._semimajor_axis_kernel is semimajor_axis_from_gravitational_parameter
    assert module.unwrapped_orbital_angle is unwrapped_orbital_angle
    time = np.linspace(-0.2, 0.2, 11)  # [day]
    options = dict(period_days=30.0, source_radius_solar=1.0, source_mass_solar=1.0,
                   lens_mass_solar=lens_mass_solar, impact_parameter=0.2, grid_size=101)
    shared = Mock(wraps=module._semimajor_axis_kernel)
    monkeypatch.setattr(module, '_semimajor_axis_kernel', shared)
    phase = Mock(wraps=unwrapped_orbital_angle)
    monkeypatch.setattr(module, 'unwrapped_orbital_angle', phase)
    actual = module.evaluate_self_lensing_model(time, **options)
    shared.assert_called_once()
    phase.assert_called_once()
    np.testing.assert_array_equal(phase.call_args.args[0], time)
    assert phase.call_args.args[1] == 30.0
    monkeypatch.setattr(module, '_semimajor_axis_kernel',
                        lambda parameter, period: (parameter * period**2 / (4.0 * np.pi**2))**(1.0 / 3.0))
    monkeypatch.setattr(module, 'unwrapped_orbital_angle', lambda value, period: 2.0 * np.pi * value / period)
    expected = module.evaluate_self_lensing_model(time, **options)
    np.testing.assert_array_equal(actual, expected)


def test_self_lensing_kepler_kernel_uses_tdpy():
    import subprocess
    import sys

    code = '''
import numpy as np
import tdpy.exoplanet
assert callable(tdpy.exoplanet.semimajor_axis_from_gravitational_parameter)
assert callable(tdpy.exoplanet.unwrapped_orbital_angle)
from chalcedon.main import _semimajor_axis_kernel, unwrapped_orbital_angle
parameter, period = 1e15, 100.
assert _semimajor_axis_kernel(parameter, period) == (parameter * period**2 / (4.0 * np.pi**2))**(1.0 / 3.0)
time = np.array([-3., 0., 4.], dtype=np.float32)
np.testing.assert_array_equal(unwrapped_orbital_angle(time, period), 2.0 * np.pi * time / period)
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_self_lensing_model_brightens_symmetrically_near_foreground_conjunction():
    time_days = np.linspace(-0.5, 0.5, 101)  # [day]

    relative_flux = chalcedon.evaluate_self_lensing_model(
        time_days, period_days=30.0, source_radius_solar=1.0, source_mass_solar=1.0,
        lens_mass_solar=0.6, impact_parameter=0.2, grid_size=301,
    )

    assert np.argmax(relative_flux) == time_days.size // 2
    np.testing.assert_allclose(relative_flux, relative_flux[::-1], atol=1e-12)
    assert np.max(relative_flux) > 1.0005


@pytest.mark.parametrize("lens_mass_solar", [9.55e-4, 0.6, 1.4, 8.0])
@pytest.mark.parametrize("grid_size", [101, 301])
def test_self_lensing_matches_exact_centered_uniform_disk(lens_mass_solar, grid_size):
    from astropy.constants import G, M_sun, R_sun, c

    separation = (G * (1.0 + lens_mass_solar) * M_sun * (30.0 * 86400.0)**2
                  / (4.0 * np.pi**2))**(1.0 / 3.0)
    radius_squared = (4.0 * G * lens_mass_solar * M_sun * separation / c**2 / R_sun**2).decompose().value
    exact_excess = np.expm1(0.5 * np.log1p(4.0 * radius_squared))
    flux = chalcedon.evaluate_self_lensing_model(
        np.array([-0.1, 0.0, 0.1]), period_days=30.0,
        source_radius_solar=1.0, source_mass_solar=1.0,
        lens_mass_solar=lens_mass_solar, limb_darkening_coefficients=(0.0, 0.0),
        grid_size=grid_size,
    )
    assert flux[1] - 1.0 == pytest.approx(exact_excess, rel=0.002)


def test_self_lensing_is_zero_at_far_side_conjunction():
    period_days = 30.0  # [day]
    time_days = np.linspace(0.0, period_days, 201)  # [day]

    relative_flux = chalcedon.evaluate_self_lensing_model(
        time_days, period_days=period_days, source_radius_solar=1.0,
        source_mass_solar=1.0, lens_mass_solar=0.6, impact_parameter=0.2,
        grid_size=301,
    )

    assert relative_flux[0] > 1.0005
    assert relative_flux[-1] > 1.0005
    assert relative_flux[100] == pytest.approx(1.0)
