"""State class for managing population and clinic data within a Nigerian state.

This class provides functionality to load and process population data, initialize clinic locations,
and calculate the population covered or uncovered by clinics within the state boundaries.
"""

import warnings
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from pyproj import CRS, Transformer
from rasterio.mask import mask
from rasterio.plot import plotting_extent
from scipy.spatial import cKDTree
from shapely.geometry import Point
from matplotlib.lines import Line2D

POPULATION_NODATA = -99999.0

DEFAULT_CLINIC_CAPACITY = 999999999


class State:
    _MAX_ALLOCATION_ROUNDS = 100

    @staticmethod
    def _validate_capacity(capacity):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("clinic_capacity must be a positive integer.")

    def __init__(self, name, clinic_radius=2.0, resolution=1, clinic_capacity=DEFAULT_CLINIC_CAPACITY):
        """Initialize a State object with population and clinic data.

        Args:
            name (str): Name of the state ('Abia' 'Adamawa' 'Akwa Ibom' 'Anambra' 'Bauchi' 
                'Bayelsa' 'Benue' 'Borno' 'Cross River' 'Delta' 'Ebonyi' 'Edo' 'Ekiti' 
                'Enugu' 'Federal Capital Territory' 'Gombe' 'Imo' 'Jigawa' 'Kaduna' 'Kano'
                'Katsina' 'Kebbi' 'Kogi' 'Kwara' 'Lagos' 'Nasarawa' 'Niger' 'Ogun' 'Ondo'
                'Osun' 'Oyo' 'Plateau' 'Rivers' 'Sokoto' 'Taraba' 'Yobe' 'Zamfara')
            clinic_radius (float): Radius around clinics to consider population covered.
            resolution (int): Resolution factor for population raster aggregation.
            clinic_capacity (int): Number of people each clinic can cover. The default is
                large enough that every clinic covers all population within its radius.
        """
        if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 1:
            raise ValueError("resolution must be a positive integer.")
        self._validate_capacity(clinic_capacity)

        self._name = name
        self._resolution = resolution
        self._clinic_capacity = clinic_capacity

        states = gpd.read_file("gadm41_NGA_shp/gadm41_NGA_1.shp")
        if states.crs is None:
            raise ValueError("The state boundaries have no CRS.")

        states = states.to_crs("EPSG:4326")
        selected = states[states["NAME_1"] == name]
        if len(selected) != 1:
            raise ValueError(f"Expected one boundary for state {name!r}.")

        self._geometry = selected.geometry.iloc[0]
        if self._geometry is None or self._geometry.is_empty:
            raise ValueError(f"State {name!r} has no geometry.")

        center = self._geometry.representative_point()
        self._metric_crs = CRS.from_proj4(
            f"+proj=aeqd +lat_0={center.y} +lon_0={center.x} "
            "+datum=WGS84 +units=m +no_defs"
        )
        self._projector = Transformer.from_crs(
            "EPSG:4326", self._metric_crs, always_xy=True
        )

        self._population, self._transform = self._init_population()
        self._build_population_tree()
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Excluded .* facilities with invalid coordinates\.",
                category=UserWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message=r"Excluded .* facilities outside the state boundary\.",
                category=UserWarning,
            )
            self._clinics = self._init_clinics()

        self.clinic_radius = clinic_radius

    @property
    def geometry(self):
        return self._geometry

    @property
    def population(self):
        return self._population
    
    @property
    def uncovered_population_grid(self):
        """Per-cell population remaining after existing clinics' capacity allocation."""
        return self._masked_population
    
    def project(self, lon, lat):
        """Project longitude/latitude (EPSG:4326) to this state's local metric
        CRS (meters, azimuthal equidistant centered on the state). Added so
        external code (e.g. coverage-optimization solvers) can build its own
        KD-tree-based distance queries consistent with this class's own.
        """
        return self._projector.transform(lon, lat)

    @property
    def cell_centers(self):
        """Longitude/latitude centers of every cell in `population`, same shape.

        Added for building candidate-site and demand-point coordinates outside
        this class (e.g. for coverage-optimization code), using the exact same
        grid alignment the class uses internally.

        Returns:
            tuple of np.ndarray: (lon, lat), each shaped like `population`.
        """
        rows, cols = np.indices(self._population.shape)
        lon = self._transform.c + (cols + 0.5) * self._transform.a
        lat = self._transform.f + (rows + 0.5) * self._transform.e
        return lon, lat

    @property
    def clinics(self):
        return self._clinics

    @property
    def clinic_radius(self):
        return self._clinic_radius

    @clinic_radius.setter
    def clinic_radius(self, radius):
        self._clinic_radius = round(radius, 3)
        self._mask_population_near_clinic()

    @property
    def clinic_capacity(self):
        return self._clinic_capacity

    @clinic_capacity.setter
    def clinic_capacity(self, capacity):
        self._validate_capacity(capacity)
        self._clinic_capacity = capacity
        self._mask_population_near_clinic()

    @property
    def uncovered_population(self):
        valid = self._masked_population != POPULATION_NODATA
        return round(self._masked_population[valid].sum())

    def _init_population(self):
        path = "nga_pop_2025_CN_100m_R2025A_v1.tif"
        with rasterio.open(path) as src:
            if src.crs != rasterio.crs.CRS.from_epsg(4326):
                raise ValueError("Expected population raster in EPSG:4326.")
            if src.transform.b != 0 or src.transform.d != 0:
                raise ValueError("Expected an unrotated raster.")
            if src.transform.a <= 0 or src.transform.e >= 0:
                raise ValueError("Expected a north-up raster.")

            image, transform = mask(
                src, [self._geometry], crop=True, filled=False
            )
            population = image[0].filled(POPULATION_NODATA)

        factor = self._resolution
        rows, cols = population.shape
        pad_rows = (-rows) % factor
        pad_cols = (-cols) % factor
        valid = population != POPULATION_NODATA
        padding = ((0, pad_rows), (0, pad_cols))
        population = np.pad(np.where(valid, population, 0), padding)
        valid = np.pad(valid, padding, constant_values=False)

        rows, cols = population.shape
        block_shape = (rows // factor, factor, cols // factor, factor)
        population = population.reshape(block_shape).sum(
            axis=(1, 3), dtype=np.float64
        )
        valid = valid.reshape(block_shape).any(axis=(1, 3))
        population[~valid] = POPULATION_NODATA

        return population, transform * Affine.scale(factor)

    def _init_clinics(self):
        path = "GRID3_NGA_Health_Facilities_v4_0_6369839985436932720.csv"
        facilities = pd.read_csv(path, low_memory=False)
        types = {
            "Clinic", "Health Center", "Health Post",
            "Primary Health Center", "Primary Health Clinic",
        }

        selected = facilities[
            facilities["functional"].str.strip().eq("Functional")
            & facilities["facility_type"].str.strip().isin(types)
        ].copy()

        lat = pd.to_numeric(selected["latitude"], errors="coerce")
        lon = pd.to_numeric(selected["longitude"], errors="coerce")
        valid = lat.between(-90, 90) & lon.between(-180, 180)

        if (~valid).any():
            warnings.warn(f"Excluded {(~valid).sum()} facilities with invalid coordinates.")

        coordinates = list(zip(lon[valid], lat[valid]))
        inside = [
            (x, y) for x, y in coordinates
            if self._geometry.covers(Point(x, y))
        ]
        if len(inside) != len(coordinates):
            warnings.warn(
                f"Excluded {len(coordinates) - len(inside)} facilities "
                "outside the state boundary."
            )
        return inside

    def _mask_population_near_clinic(self):
        """Reduce the uncovered population using each clinic's capacity."""
        clinic_capacity = self._clinic_capacity
        if not self._clinics:
            self._masked_population = self._population.copy()
            return

        masked = self._population.astype(np.float64)
        self._masked_population = masked
        if self._population_tree is None:
            return

        # (clinic, cell) pairs, found with a KD-tree instead of scanning the raster.
        lon, lat = np.array(self._clinics).T
        x, y = self._projector.transform(lon, lat)
        reach = self._population_tree.query_ball_point(
            np.column_stack((x, y)), self._clinic_radius * 1000
        )
        counts = np.fromiter((len(r) for r in reach), dtype=np.intp)
        pair_clinic = np.repeat(np.arange(len(reach)), counts)
        pair_tree = np.fromiter(
            (i for r in reach for i in r), dtype=np.intp, count=counts.sum()
        )
        pair_cell = self._pop_indices[pair_tree]

        flat = masked.ravel()  # view of masked
        remaining = np.full(len(reach), float(clinic_capacity))
        n_clinics = len(reach)

        # All clinics act at once each round: a clinic splits its remaining
        # capacity equally over cells in reach that still have people, and
        # cells claimed by several clinics are shared out proportionally.
        # Capacity left over after cells empty is redistributed next round.
        for _ in range(self._MAX_ALLOCATION_ROUNDS):
            has_people = flat[pair_cell] > 1e-9
            open_cells = np.bincount(
                pair_clinic[has_people], minlength=n_clinics
            )
            share = np.divide(
                remaining, open_cells,
                out=np.zeros(n_clinics), where=open_cells > 0,
            )
            request = np.where(has_people, share[pair_clinic], 0.0)
            demand = np.bincount(pair_cell, weights=request, minlength=flat.size)
            scale = np.divide(
                flat, demand, out=np.ones(flat.size), where=demand > 0
            )
            grant = request * np.minimum(scale[pair_cell], 1.0)
            used = grant.sum()
            if used < 1e-6:
                break
            flat -= np.bincount(pair_cell, weights=grant, minlength=flat.size)
            remaining -= np.bincount(pair_clinic, weights=grant, minlength=n_clinics)
            np.maximum(flat, 0, out=flat)
            if remaining.max() < 1e-6:
                break

        masked[self._population == POPULATION_NODATA] = POPULATION_NODATA

    def _build_population_tree(self):
        self._pop_indices = np.flatnonzero(
            (self._population != 0) & (self._population != POPULATION_NODATA)
        )
        if self._pop_indices.size == 0:
            self._population_tree = None
            return

        rows, cols = np.unravel_index(self._pop_indices, self._population.shape)
        lon = self._transform.c + (cols + 0.5) * self._transform.a
        lat = self._transform.f + (rows + 0.5) * self._transform.e
        x, y = self._projector.transform(lon, lat)
        self._population_tree = cKDTree(np.column_stack((x, y)))

    def population_near(self, locations, exclude_already_covered=False):
        """Sum population near any (longitude, latitude) location.

        Args:
            locations (list of tuple): List of (longitude, latitude) pairs.
            exclude_already_covered (bool): If True, exclude population already covered by clinics.

        Returns:
            int: Total population near the specified locations.
        """
        locations = list(locations)
        if not locations:
            return 0.0

        coords = np.asarray(locations, dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError("Locations must be (longitude, latitude) pairs.")
        if (
            not np.isfinite(coords).all()
            or np.any(np.abs(coords[:, 0]) > 180)
            or np.any(np.abs(coords[:, 1]) > 90)
        ):
            raise ValueError("Invalid longitude or latitude.")

        if self._population_tree is None:
            return 0.0

        x, y = self._projector.transform(coords[:, 0], coords[:, 1])
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("Could not project one or more locations.")

        matches = self._population_tree.query_ball_point(
            np.column_stack((x, y)), self._clinic_radius * 1000
        )
        unique_cells = set()
        for nearby in matches:
            unique_cells.update(nearby)

        tree_indices = np.fromiter(unique_cells, dtype=np.intp)
        raster_indices = self._pop_indices[tree_indices]
        population = (
            self._masked_population if exclude_already_covered
            else self._population
        )
        return round(population.ravel()[raster_indices].sum())

    def plot_population(
        self, apply_mask=True, show_clinics=True,
        show_geometry=True, additional_clinic_locations=None, 
        show_info=True, show_clinic_radius=False,
    ):
        """Plot the population map with optional clinic locations and geometry.

        Args:
            apply_mask (bool): If True, use the masked population data (excludes already covered population).
            show_clinics (bool): If True, display clinic locations as points on the map.
            show_geometry (bool): If True, display the boundary geometry of the state.
            additional_clinic_locations (list of tuple): Extra clinic locations to display list of (longitude, latitude).
            show_info (bool): If True, display additional information on the plot.
            show_clinic_radius (bool): If True, display the clinic coverage radius.

        Returns:
            tuple: Matplotlib figure and axis objects.
        """
        data = self._masked_population if apply_mask else self._population
        data = np.ma.masked_equal(data, POPULATION_NODATA)
        population = np.ma.masked_equal(self._population, POPULATION_NODATA)
        vmin = population.min() if population.count() else None
        vmax = population.max() if population.count() else None
        fig, ax = plt.subplots(figsize=(10, 8))
        image = ax.imshow(
            data,
            extent=plotting_extent(data, self._transform),
            origin="upper",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
        )

        if show_geometry:
            gpd.GeoSeries([self._geometry], crs="EPSG:4326").boundary.plot(
                ax=ax, color="black"
            )
        if show_clinic_radius and self._clinic_radius > 0 and self._clinics:
            longitude, latitude = zip(*self._clinics)
            points = gpd.GeoSeries(
                gpd.points_from_xy(longitude, latitude),
                crs="EPSG:4326",
            )

            circles = points.to_crs(self._metric_crs).buffer(
                self._clinic_radius * 1000
            )

            from shapely.ops import unary_union
            circles = gpd.GeoSeries([unary_union(circles)], crs=self._metric_crs)

            circles.to_crs("EPSG:4326").boundary.plot(
                ax=ax, color="red", linestyle="--", linewidth=1
            )
        if show_clinics and self._clinics:
            x, y = zip(*self._clinics)
            ax.scatter(x, y, s=3, c="red", label="Clinics")

        if additional_clinic_locations is not None:
            coords = np.asarray(additional_clinic_locations, dtype=float)

            # Keep support for a single (longitude, latitude) pair.
            if coords.shape == (2,):
                coords = coords.reshape(1, 2)

            if coords.size:
                if coords.ndim != 2 or coords.shape[1] != 2:
                    raise ValueError("Expected (longitude, latitude) pairs.")
                if (
                    not np.isfinite(coords).all()
                    or np.any(np.abs(coords[:, 0]) > 180)
                    or np.any(np.abs(coords[:, 1]) > 90)
                ):
                    raise ValueError("Invalid longitude or latitude.")
                
                ax.scatter(coords[:, 0], coords[:, 1], c="yellow",
                        label="Additional clinics",
                        marker="*",  # or 's', '^', etc.
                        edgecolors="black",
                        linewidths=1,
                        s=400)

                if self._clinic_radius > 0:
                    points = gpd.GeoSeries(
                        gpd.points_from_xy(coords[:, 0], coords[:, 1]),
                        crs="EPSG:4326",
                    )
                    circles = points.to_crs(self._metric_crs).buffer(
                        self._clinic_radius * 1000
                    )
                    circles.to_crs("EPSG:4326").boundary.plot(ax=ax, linewidth=1, linestyle="--", color="magenta")

        handles, labels = ax.get_legend_handles_labels()

        if show_clinic_radius and self._clinic_radius > 0 and self._clinics:
            handles.append(Line2D([], [], color="red", linestyle="--", linewidth=1))
            labels.append(f"Clinic radius")

        if handles:
            ax.legend(handles, labels)
        if show_info:
            txt = "Clinic Capacity: " + str(self._clinic_capacity)
            txt += f" Radius: {self._clinic_radius} km, Uncovered population: {self.uncovered_population}"
            if additional_clinic_locations is not None:
                txt += (
                    f"\nNew clinics ({len(additional_clinic_locations)}) population within "
                    f"{self._clinic_radius} km (uncapacitated, no per-clinic capacity limit): "
                    f"{self.population_near(additional_clinic_locations, exclude_already_covered=True)}"
                )
            ax.text(
                0.5, -0.1,
                txt,
                ha="center", va="top", transform=ax.transAxes
            )
        fig.colorbar(image, ax=ax, label="Uncovered population")
        ax.set_title(f"Uncovered population in {self._name}")

        left, right, bottom, top = plotting_extent(
            self._population, self._transform
        )
        ax.set_xlim(left, right)
        ax.set_ylim(bottom, top)

        return fig, ax

