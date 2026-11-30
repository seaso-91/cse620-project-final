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

class State:
    def __init__(self, name, clinic_radius=2.0, resolution=1):
        """Initialize a State object with population and clinic data.

        Args:
            name (str): Name of the state ('Abia' 'Adamawa' 'Akwa Ibom' 'Anambra' 'Bauchi' 
                'Bayelsa' 'Benue' 'Borno' 'Cross River' 'Delta' 'Ebonyi' 'Edo' 'Ekiti' 
                'Enugu' 'Federal Capital Territory' 'Gombe' 'Imo' 'Jigawa' 'Kaduna' 'Kano'
                'Katsina' 'Kebbi' 'Kogi' 'Kwara' 'Lagos' 'Nasarawa' 'Niger' 'Ogun' 'Ondo'
                'Osun' 'Oyo' 'Plateau' 'Rivers' 'Sokoto' 'Taraba' 'Yobe' 'Zamfara')
            clinic_radius (float): Radius around clinics to consider population covered.
            resolution (int): Resolution factor for population raster aggregation.
        """
        if isinstance(resolution, bool) or not isinstance(resolution, int) or resolution < 1:
            raise ValueError("resolution must be a positive integer.")

        self._name = name
        self._resolution = resolution

        states = gpd.read_file(r"gadm41_NGA_shp\gadm41_NGA_1.shp")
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

        if self._clinics:
            lon, lat = np.array(self._clinics).T
            x, y = self._projector.transform(lon, lat)
            self._clinic_tree = cKDTree(np.column_stack((x, y)))
        else:
            self._clinic_tree = None
            
        self.clinic_radius = clinic_radius

    @property
    def geometry(self):
        return self._geometry

    @property
    def population(self):
        return self._population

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
            facilities["state_standard"].str.strip().eq(self._name)
            & facilities["functional"].str.strip().eq("Functional")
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

    def _near_mask(self, tree, distance):
        """Find raster cell centers within distance kilometers of a tree point."""
        rows, cols = self._population.shape
        result = np.zeros((rows, cols), dtype=bool)
        x = self._transform.c + (np.arange(cols) + 0.5) * self._transform.a

        for start in range(0, rows, 128):
            stop = min(start + 128, rows)
            y = self._transform.f + (
                np.arange(start, stop) + 0.5
            ) * self._transform.e

            xx, yy = np.meshgrid(x, y)
            px, py = self._projector.transform(xx, yy)
            distances, _ = tree.query(np.column_stack((px.ravel(), py.ravel())))
            result[start:stop] = distances.reshape(xx.shape) <= distance * 1000

        return result

    def _mask_population_near_clinic(self):
        covered = self._near_mask(self._clinic_tree, self._clinic_radius)
        masked = np.where(
            covered & (self._population != POPULATION_NODATA), 0, self._population
        )
        self._masked_population = masked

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
                ax=ax, color="red", linestyle="--", linewidth=0.5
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
                    circles.to_crs("EPSG:4326").boundary.plot(ax=ax, linewidth=0.5, linestyle="--", color="magenta")

        handles, labels = ax.get_legend_handles_labels()

        if show_clinic_radius and self._clinic_radius > 0 and self._clinics:
            handles.append(Line2D([], [], color="red", linestyle="--", linewidth=0.8))
            labels.append(f"Clinic radius")

        if handles:
            ax.legend(handles, labels)
        if show_info:
            txt = f"Clinic Radius: {self._clinic_radius} km, Uncovered population: {self.uncovered_population}"
            if additional_clinic_locations is not None:
                txt += f"\nNew clinics ({len(additional_clinic_locations)}) additional coverage: {self.population_near(additional_clinic_locations, exclude_already_covered=True)}"
            ax.text(
                0.5, -0.1,
                txt,
                ha="center", va="top", transform=ax.transAxes
            )
        fig.colorbar(image, ax=ax, label="Population")
        ax.set_title(f"Population in {self._name}")

        left, right, bottom, top = plotting_extent(
            self._population, self._transform
        )
        ax.set_xlim(left, right)
        ax.set_ylim(bottom, top)

        return fig, ax

