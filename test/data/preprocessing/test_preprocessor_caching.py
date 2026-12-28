"""
Comprehensive tests for the preprocessing caching mechanism (Stage 1, boundary, preprocessed).

Tests write cache to disk, load it back, and assert data and behaviour are correct.
Target: close to 100% coverage of cache-related paths in PreProcessor.pipeline() and FileSystemCache.
"""

from __future__ import annotations

import numpy as np
import pytest
from pathlib import Path

from picid.data.data_objects import SplitDatasetContainer
from picid.data.datasources.base.exceptions import (
    DatasourceContractError,
    DatasourceLoadError,
    DatasourceSplitError,
)
from picid.data.preprocessing.preprocessor import PreProcessor
from picid.data.cache.offline import FileSystemCache
from picid.exceptions import PreprocessingDatasourceError
from picid.transforms.base.transform_manager import ConfigTransformManager
from picid.transforms.base.transform_pipeline import TransformPipeline
from picid.transforms.base.data_transform import DataTransform
from picid.utils.hash_utils import compute_cache_key, ensure_serializable

from sklearn.utils.validation import check_is_fitted

from test.transforms.base.conftest import DummyStatelessTransform, ParametrizedScalingTransform
from test.data.preprocessing.test_preprocessor import _PreprocessingErrorDatasource


# -----------------------------------------------------------------------------
# Picklable datasource for pipeline tests (Stage 1 cache stores datasource + meta)
# -----------------------------------------------------------------------------


class _PicklableDatasource:
    """Minimal datasource that returns a SplitDatasetContainer and is picklable."""

    def __init__(
        self, seed: int = 0, n_units: int = 2, n_samples: int = 20, n_features: int = 3
    ):
        self._seed = seed
        self._n_units = n_units
        self._n_samples = n_samples
        self._n_features = n_features
        self._container: SplitDatasetContainer | None = None
        # For cache key stability; must be serializable
        self._init_kwargs = {
            "seed": seed,
            "n_units": n_units,
            "n_samples": n_samples,
            "n_features": n_features,
        }

    def load_data(self) -> None:
        pass

    def split_data(self) -> None:
        pass

    def get_meta_data(self) -> dict:
        return {"seed": self._seed, "n_units": self._n_units}

    def get_data(self) -> SplitDatasetContainer:
        if self._container is None:
            rng = np.random.default_rng(self._seed)
            self._container = SplitDatasetContainer(
                features={
                    "train": [
                        rng.standard_normal((self._n_samples, self._n_features))
                        for _ in range(self._n_units)
                    ],
                    "val": [
                        rng.standard_normal((self._n_samples // 2, self._n_features))
                        for _ in range(self._n_units)
                    ],
                    "test": [
                        rng.standard_normal((self._n_samples // 2, self._n_features))
                        for _ in range(self._n_units)
                    ],
                },
                target={
                    "train": [
                        rng.standard_normal((self._n_samples, 1))
                        for _ in range(self._n_units)
                    ],
                    "val": [
                        rng.standard_normal((self._n_samples // 2, 1))
                        for _ in range(self._n_units)
                    ],
                    "test": [
                        rng.standard_normal((self._n_samples // 2, 1))
                        for _ in range(self._n_units)
                    ],
                },
            )
        return self._container

    def get_cache_fingerprint(self) -> dict:
        return dict(self._init_kwargs)


# -----------------------------------------------------------------------------
# Transform configs (DummyStatelessTransform from base conftest)
# -----------------------------------------------------------------------------

_TRANSFORM_CONFIG_NO_CACHE_POINT = {
    "t1": {
        "transform": {
            "_target_": "test.transforms.base.conftest.DummyStatelessTransform"
        },
        "metadata": {"apply_to": "features", "assign_to": "features"},
    },
    "t2": {
        "transform": {
            "_target_": "test.transforms.base.conftest.DummyStatelessTransform"
        },
        "metadata": {"apply_to": "features", "assign_to": "features"},
    },
}

_TRANSFORM_CONFIG_WITH_CACHE_POINT = {
    "t1": {
        "transform": {
            "_target_": "test.transforms.base.conftest.DummyStatelessTransform"
        },
        "metadata": {"apply_to": "features", "assign_to": "features"},
    },
    "heavy": {
        "transform": {
            "_target_": "test.transforms.base.conftest.DummyStatelessTransform"
        },
        "metadata": {
            "apply_to": "features",
            "assign_to": "features",
            "cache_point": True,
        },
    },
    "light": {
        "transform": {
            "_target_": "test.transforms.base.conftest.DummyStatelessTransform"
        },
        "metadata": {"apply_to": "features", "assign_to": "features"},
    },
}

# Same as above but with a different light transform metadata (to simulate "changed light config")
_TRANSFORM_CONFIG_LIGHT_CHANGED = {
    "t1": _TRANSFORM_CONFIG_WITH_CACHE_POINT["t1"],
    "heavy": _TRANSFORM_CONFIG_WITH_CACHE_POINT["heavy"],
    "light": {
        "transform": {
            "_target_": "test.transforms.base.conftest.DummyStatelessTransform"
        },
        "metadata": {
            "apply_to": "features",
            "assign_to": "features",
            "extra_param": "changed",
        },
    },
}

# heavy is the LAST transform in Run 1 (cache_point at end of chain).
# This is the scenario that triggers the boundary-restore bug: after restoring
# the boundary cache, the saved transforms object has no transforms after "heavy",
# so get_transform_names_after("heavy") would return [] without the fix.
_TRANSFORM_CONFIG_HEAVY_IS_LAST = {
    "t1": {
        "transform": {
            "_target_": "test.transforms.base.conftest.DummyStatelessTransform"
        },
        "metadata": {"apply_to": "features", "assign_to": "features"},
    },
    "heavy": {
        "transform": {
            "_target_": "test.transforms.base.conftest.DummyStatelessTransform"
        },
        "metadata": {
            "apply_to": "features",
            "assign_to": "features",
            "cache_point": True,
        },
    },
}

# Run 2: same t1 + heavy, then two new trailing transforms added after the boundary.
_TRANSFORM_CONFIG_HEAVY_IS_LAST_EXTENDED = {
    "t1": _TRANSFORM_CONFIG_HEAVY_IS_LAST["t1"],
    "heavy": _TRANSFORM_CONFIG_HEAVY_IS_LAST["heavy"],
    "light": {
        "transform": {
            "_target_": "test.transforms.base.conftest.DummyStatelessTransform"
        },
        "metadata": {"apply_to": "features", "assign_to": "features"},
    },
    "extra": {
        "transform": {
            "_target_": "test.transforms.base.conftest.DummyStatelessTransform"
        },
        "metadata": {"apply_to": "features", "assign_to": "features"},
    },
}


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
def cache_dir(tmp_path):
    return str(tmp_path / "cache")


@pytest.fixture
def library_dir(tmp_path):
    """A stable directory with a dummy file for compute_cache_key (extensions=[".py"])."""
    d = tmp_path / "library"
    d.mkdir()
    (d / "dummy.py").write_text("# cache key seed")
    return str(d)


@pytest.fixture
def datasource():
    return _PicklableDatasource(seed=42, n_units=2, n_samples=20, n_features=3)


@pytest.fixture
def manager_no_cache_point():
    return ConfigTransformManager(transforms_config=_TRANSFORM_CONFIG_NO_CACHE_POINT)


@pytest.fixture
def manager_with_cache_point():
    return ConfigTransformManager(transforms_config=_TRANSFORM_CONFIG_WITH_CACHE_POINT)


@pytest.fixture
def manager_light_changed():
    return ConfigTransformManager(transforms_config=_TRANSFORM_CONFIG_LIGHT_CHANGED)


def _assert_containers_equal(
    c1: SplitDatasetContainer, c2: SplitDatasetContainer
) -> None:
    """Assert two SplitDatasetContainers have the same keys and array values."""
    assert set(c1.keys()) == set(c2.keys())
    for key in c1.keys():
        for split in c1[key].keys():
            a1 = c1[key][split]
            a2 = c2[key][split]
            assert len(a1) == len(a2)
            for u1, u2 in zip(a1, a2):
                np.testing.assert_array_almost_equal(np.asarray(u1), np.asarray(u2))


# -----------------------------------------------------------------------------
# Pipeline caching: full preprocessed hit
# -----------------------------------------------------------------------------


class TestPipelinePreprocessedCache:
    """Full pipeline with cache: first run writes, second run hits preprocessed."""

    def test_first_run_writes_preprocessed_to_disk(
        self, cache_dir, library_dir, datasource, manager_no_cache_point
    ):
        preprocessor = PreProcessor(
            datasource=datasource,
            transforms=manager_no_cache_point,
        )
        preprocessor.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
        )
        # Stage 1 and Stage 2 should have written
        cache = FileSystemCache()
        datasource_config = ensure_serializable(datasource.get_cache_fingerprint())
        transforms_config = ensure_serializable(manager_no_cache_point.config)
        preprocessed_config = {
            "datasource": datasource_config,
            "transforms": transforms_config,
        }
        expected_hash = compute_cache_key(
            config=preprocessed_config,
            library_dir=[library_dir, library_dir],
            extensions=[".py"],
        )
        meta = cache.load_metadata(
            cache_dir, stage="preprocessed", cache_key=expected_hash
        )
        assert meta is not None
        stored_config, stored_hash = meta
        assert stored_hash == expected_hash
        data, saved_objects = cache.load_data(
            cache_dir, stage="preprocessed", cache_key=expected_hash
        )
        assert data is not None
        assert "transforms" in saved_objects
        assert "meta_data" in saved_objects
        assert hasattr(data, "features") and hasattr(data, "target")

    def test_second_run_same_config_hits_preprocessed_returns_same_data(
        self, cache_dir, library_dir, datasource, manager_no_cache_point
    ):
        preprocessor = PreProcessor(
            datasource=datasource,
            transforms=manager_no_cache_point,
        )
        result1 = preprocessor.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
        )
        result2 = preprocessor.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
        )
        _assert_containers_equal(result1, result2)

    def test_cache_disabled_no_preprocessed_write(
        self, tmp_path, datasource, manager_no_cache_point
    ):
        """With cache paths None and cache_preprocessed False, pipeline runs but does not use cache."""
        preprocessor = PreProcessor(
            datasource=datasource,
            transforms=manager_no_cache_point,
        )
        result = preprocessor.pipeline(
            data_cache_path=None,
            data_library_part_path=None,
            transform_library_part_path=None,
            cache_preprocessed=False,
        )
        assert result is not None
        # No cache dir was passed, so nothing under tmp_path
        assert not (tmp_path / "preprocessed").exists()

    def test_cached_pipeline_wraps_cache_fingerprint_datasource_error(
        self, cache_dir, library_dir, manager_no_cache_point
    ):
        """Cached pipeline should wrap get_cache_fingerprint failures with stage context."""
        datasource = _PreprocessingErrorDatasource(
            cache_error=DatasourceContractError("fingerprint failed"),
        )
        preprocessor = PreProcessor(
            datasource=datasource,
            transforms=manager_no_cache_point,
        )

        with pytest.raises(PreprocessingDatasourceError) as exc_info:
            preprocessor.pipeline(
                data_cache_path=cache_dir,
                data_library_part_path=library_dir,
                transform_library_part_path=library_dir,
                cache_preprocessed=True,
            )

        exc = exc_info.value
        assert exc.stage == "get_cache_fingerprint"
        assert exc.datasource_type == "_PreprocessingErrorDatasource"
        assert exc.datasource_name == "faulty"
        assert exc.datasource_error_type == "DatasourceContractError"

    @pytest.mark.parametrize(
        ("datasource_kwargs", "stage", "error_type"),
        [
            (
                {"load_error": DatasourceLoadError("load failed")},
                "load_data",
                "DatasourceLoadError",
            ),
            (
                {"split_error": DatasourceSplitError("split failed")},
                "split_data",
                "DatasourceSplitError",
            ),
        ],
    )
    def test_cached_pipeline_wraps_load_and_split_failures(
        self,
        cache_dir,
        library_dir,
        manager_no_cache_point,
        datasource_kwargs,
        stage,
        error_type,
    ):
        """Cached pipeline should wrap load/split datasource failures with stage context."""
        datasource = _PreprocessingErrorDatasource(**datasource_kwargs)
        preprocessor = PreProcessor(
            datasource=datasource,
            transforms=manager_no_cache_point,
        )

        with pytest.raises(PreprocessingDatasourceError) as exc_info:
            preprocessor.pipeline(
                data_cache_path=cache_dir,
                data_library_part_path=library_dir,
                transform_library_part_path=library_dir,
                cache_preprocessed=True,
            )

        exc = exc_info.value
        assert exc.stage == stage
        assert exc.datasource_type == "_PreprocessingErrorDatasource"
        assert exc.datasource_name == "faulty"
        assert exc.datasource_error_type == error_type

    def test_cached_pipeline_does_not_wrap_assertion_error_in_cache_fingerprint(
        self, cache_dir, library_dir, manager_no_cache_point
    ):
        """AssertionError invariants from get_cache_fingerprint should bubble unchanged."""
        datasource = _PreprocessingErrorDatasource(
            cache_error=AssertionError("fingerprint invariant"),
        )
        preprocessor = PreProcessor(
            datasource=datasource,
            transforms=manager_no_cache_point,
        )

        with pytest.raises(AssertionError, match="fingerprint invariant"):
            preprocessor.pipeline(
                data_cache_path=cache_dir,
                data_library_part_path=library_dir,
                transform_library_part_path=library_dir,
                cache_preprocessed=True,
            )


# -----------------------------------------------------------------------------
# Pipeline caching: Stage 1 (loaded_and_splitted_data)
# -----------------------------------------------------------------------------


class TestPipelineStage1Cache:
    """Stage 1 cache: load/split once, reuse on second run."""

    def test_stage1_written_when_cache_enabled(
        self, cache_dir, library_dir, datasource, manager_no_cache_point
    ):
        preprocessor = PreProcessor(
            datasource=datasource,
            transforms=manager_no_cache_point,
        )
        preprocessor.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
        )
        stage1_dir = Path(cache_dir) / "loaded_and_splitted_data"
        assert stage1_dir.exists()
        assert (stage1_dir / "data.pkl").exists()
        assert (stage1_dir / "metadata.pkl").exists()
        assert (stage1_dir / "hash.txt").exists()

    def test_no_cache_point_does_not_create_boundary_dir(
        self, cache_dir, library_dir, datasource, manager_no_cache_point
    ):
        """When no transform has cache_point, pipeline never touches boundary stage."""
        preprocessor = PreProcessor(
            datasource=datasource,
            transforms=manager_no_cache_point,
        )
        preprocessor.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
        )
        boundary_dir = Path(cache_dir) / "boundary"
        assert not boundary_dir.exists()


# -----------------------------------------------------------------------------
# Pipeline caching: boundary save and restore
# -----------------------------------------------------------------------------


class TestPipelineBoundaryCache:
    """Boundary cache: save after heavy transform, restore and run only light transforms."""

    def test_first_run_with_cache_point_writes_boundary_and_preprocessed(
        self, cache_dir, library_dir, datasource, manager_with_cache_point
    ):
        preprocessor = PreProcessor(
            datasource=datasource,
            transforms=manager_with_cache_point,
        )
        preprocessor.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=True,
        )
        # Boundary cache exists (after "heavy")
        boundary_names = manager_with_cache_point.get_cache_point_names()
        assert "heavy" in boundary_names
        boundary_config = {
            "datasource": ensure_serializable(datasource.get_cache_fingerprint()),
            "transforms": manager_with_cache_point.get_config_up_to_and_including(
                "heavy"
            ),
        }
        boundary_key = compute_cache_key(
            config=boundary_config,
            library_dir=[library_dir, library_dir],
            extensions=[".py"],
        )
        cache = FileSystemCache()
        meta = cache.load_metadata(cache_dir, stage="boundary", cache_key=boundary_key)
        assert meta is not None
        boundary_data, saved_objects = cache.load_data(
            cache_dir, stage="boundary", cache_key=boundary_key
        )
        assert boundary_data is not None
        assert "transforms" in saved_objects

    def test_second_run_unchanged_config_hits_preprocessed(
        self, cache_dir, library_dir, datasource, manager_with_cache_point
    ):
        preprocessor = PreProcessor(
            datasource=datasource,
            transforms=manager_with_cache_point,
        )
        r1 = preprocessor.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=True,
        )
        r2 = preprocessor.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
        )
        _assert_containers_equal(r1, r2)

    def test_light_config_changed_restores_from_boundary_runs_only_light(
        self,
        cache_dir,
        library_dir,
        datasource,
        manager_with_cache_point,
        manager_light_changed,
    ):
        # Run 1: full pipeline with cache_point → boundary + preprocessed written
        preprocessor1 = PreProcessor(
            datasource=datasource,
            transforms=manager_with_cache_point,
        )
        result_full = preprocessor1.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=True,
        )
        # Run 2: "light" config changed → full preprocessed miss, boundary hit, run only light
        preprocessor2 = PreProcessor(
            datasource=datasource,
            transforms=manager_light_changed,
        )
        result_restored = preprocessor2.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=True,
        )
        # Result should still be a valid container with same structure (features/target, splits)
        assert set(result_restored.keys()) == set(result_full.keys())
        for key in result_restored.keys():
            assert set(result_restored[key].keys()) == set(result_full[key].keys())
        # Data may differ slightly because light transform metadata changed (extra_param),
        # but shapes must match
        for key in result_restored.keys():
            for split in result_restored[key].keys():
                assert len(result_restored[key][split]) == len(result_full[key][split])

    def test_save_boundary_caches_false_does_not_write_boundaries(
        self, cache_dir, library_dir, datasource, manager_with_cache_point
    ):
        preprocessor = PreProcessor(
            datasource=datasource,
            transforms=manager_with_cache_point,
        )
        preprocessor.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=False,
        )
        boundary_dir = Path(cache_dir) / "boundary"
        # Pipeline may create boundary subdirs when probing load_metadata; we must not have written data.pkl
        for subdir in boundary_dir.iterdir() if boundary_dir.exists() else []:
            assert not (
                subdir / "data.pkl"
            ).exists(), "save_boundary_caches=False should not write boundary data"

    def test_extended_chain_restores_from_boundary_and_runs_new_trailing_transforms(
        self, cache_dir, library_dir, datasource
    ):
        """
        Regression test for the boundary-restore bug: when the cache_point is the
        last transform in Run 1 and Run 2 adds new trailing transforms, those new
        transforms must be applied after restoring from the boundary cache.

        Without the fix, get_transform_names_after(boundary_name) is called on the
        saved (N-transform) object, which has no transforms after the boundary, so
        the tail is empty and the new transforms are silently skipped.
        """
        manager_short = ConfigTransformManager(
            transforms_config=_TRANSFORM_CONFIG_HEAVY_IS_LAST
        )
        manager_extended = ConfigTransformManager(
            transforms_config=_TRANSFORM_CONFIG_HEAVY_IS_LAST_EXTENDED
        )

        # Run 1: 2 transforms (t1, heavy). Writes boundary after "heavy" + preprocessed.
        preprocessor1 = PreProcessor(datasource=datasource, transforms=manager_short)
        preprocessor1.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=True,
        )

        # Run 2: 4 transforms (t1, heavy, light, extra). Boundary valid for t1+heavy;
        # must run light + extra afterward.
        preprocessor2 = PreProcessor(datasource=datasource, transforms=manager_extended)
        result = preprocessor2.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=True,
        )

        assert result is not None
        assert set(result.keys()) == {"features", "target"}
        for key in result.keys():
            assert set(result[key].keys()) == {"train", "val", "test"}

    def test_extended_chain_preprocessed_cache_stores_full_transforms(
        self, cache_dir, library_dir, datasource
    ):
        """
        Regression test for the secondary bug: after a boundary restore with a
        longer current chain, the preprocessed cache must store the full (M-transform)
        manager, not the truncated (N-transform) boundary snapshot.
        """
        manager_short = ConfigTransformManager(
            transforms_config=_TRANSFORM_CONFIG_HEAVY_IS_LAST
        )
        manager_extended = ConfigTransformManager(
            transforms_config=_TRANSFORM_CONFIG_HEAVY_IS_LAST_EXTENDED
        )

        # Run 1: writes boundary + preprocessed with 2-transform chain.
        preprocessor1 = PreProcessor(datasource=datasource, transforms=manager_short)
        preprocessor1.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=True,
        )

        # Run 2: restores from boundary, runs light+extra, writes preprocessed.
        preprocessor2 = PreProcessor(datasource=datasource, transforms=manager_extended)
        preprocessor2.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=True,
        )

        # Verify the preprocessed cache stores the full 4-transform manager.
        preprocessed_config = {
            "datasource": ensure_serializable(datasource._init_kwargs),
            "transforms": ensure_serializable(manager_extended.config),
        }
        preprocessed_key = compute_cache_key(
            config=preprocessed_config,
            library_dir=[library_dir, library_dir],
            extensions=[".py"],
        )
        cache = FileSystemCache()
        _, saved = cache.load_data(
            cache_dir, stage="preprocessed", cache_key=preprocessed_key
        )
        assert set(saved["transforms"].get_transform_names()) == {
            "t1",
            "heavy",
            "light",
            "extra",
        }


# -----------------------------------------------------------------------------
# PreProcessor with TransformPipeline (library path)
# -----------------------------------------------------------------------------


class TestPreProcessorWithTransformPipelineNoCache:
    """PreProcessor accepts TransformPipeline and runs pipeline without cache."""

    def test_pipeline_with_transform_pipeline_returns_container(self, datasource):
        pipeline = TransformPipeline(
            [
                DataTransform(
                    "t1",
                    DummyStatelessTransform(),
                    {"apply_to": "features", "assign_to": "features"},
                ),
            ]
        )
        preprocessor = PreProcessor(
            datasource=datasource,
            transforms=pipeline,
        )
        result = preprocessor.pipeline()
        assert result is not None
        assert hasattr(result, "features") and hasattr(result, "target")
        assert (
            "train" in result.features
            and "val" in result.features
            and "test" in result.features
        )


class TestPreProcessorWithTransformPipelineWithCache:
    """PreProcessor with TransformPipeline uses same three-tier cache as ConfigTransformManager."""

    def test_two_runs_with_cache_preprocessed_second_hits_cache(
        self, cache_dir, library_dir, datasource
    ):
        pipeline = TransformPipeline(
            [
                DataTransform(
                    "t1",
                    DummyStatelessTransform(),
                    {"apply_to": "features", "assign_to": "features"},
                ),
            ]
        )
        preprocessor = PreProcessor(
            datasource=datasource,
            transforms=pipeline,
        )
        result1 = preprocessor.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
        )
        result2 = preprocessor.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
        )
        _assert_containers_equal(result1, result2)
        # Preprocessed cache should exist
        cache = FileSystemCache()
        config = {
            "datasource": ensure_serializable(datasource.get_cache_fingerprint()),
            "transforms": ensure_serializable(pipeline.config),
        }
        key = compute_cache_key(
            config=config,
            library_dir=[library_dir, library_dir],
            extensions=[".py"],
        )
        meta = cache.load_metadata(cache_dir, stage="preprocessed", cache_key=key)
        assert meta is not None


# -----------------------------------------------------------------------------
# FileSystemCache: preprocessed and boundary load when missing
# -----------------------------------------------------------------------------


class TestCacheLoadWhenMissing:
    """load_metadata / load_data when cache is missing."""

    def test_load_metadata_preprocessed_missing_returns_none(self, tmp_path):
        cache = FileSystemCache()
        meta = cache.load_metadata(
            str(tmp_path), stage="preprocessed", cache_key="nonexistent_key"
        )
        assert meta is None

    def test_load_data_preprocessed_missing_returns_none(self, tmp_path):
        cache = FileSystemCache()
        # load_data returns (data, metadata) from joblib; when files missing it returns None
        result = cache.load_data(
            str(tmp_path), stage="preprocessed", cache_key="nonexistent_key"
        )
        assert result is None


# -----------------------------------------------------------------------------
# Boundary cache: stateful (sklearn) transform fitted state is preserved
# -----------------------------------------------------------------------------


class TestBoundaryCachePreservesStatefulTransforms:
    """
    Regression test for: NotFittedError when a sklearn scaler that was fitted
    before a boundary cache point is used for inverse-transforming predictions.

    The bug: _try_restore_from_boundary loaded the cached DatasetContainer but
    discarded saved["transforms"], leaving the in-process ConfigTransformManager
    with an unfitted scaler.  get_cached_transform_manager() then returned this
    unfitted manager to the evaluator, which raised NotFittedError on the first
    validation step.

    The fix: restore pp.transforms = saved["transforms"] in _try_restore_from_boundary
    so the fitted scaler state survives the cache round-trip.
    """

    # MinMaxScalerSklearn fitted on "target" BEFORE the boundary cache point.
    _CONFIG_SCALER_BEFORE_BOUNDARY = {
        "scaler": {
            "transform": {
                "_target_": "picid.transforms.base_transforms.scaler.MinMaxScalerSklearn"
            },
            "metadata": {
                "apply_to": "target",
                "assign_to": "target",
                "fit_on": "train",
            },
        },
        "heavy": {
            "transform": {
                "_target_": "test.transforms.base.conftest.DummyStatelessTransform"
            },
            "metadata": {
                "apply_to": "features",
                "assign_to": "features",
                "cache_point": True,
            },
        },
        "light": {
            "transform": {
                "_target_": "test.transforms.base.conftest.DummyStatelessTransform"
            },
            "metadata": {"apply_to": "features", "assign_to": "features"},
        },
    }

    # Identical scaler + heavy; "light" has extra_param to bust the preprocessed cache
    # but leave the boundary cache valid, forcing a boundary restore on run 2.
    _CONFIG_LIGHT_CHANGED = {
        "scaler": _CONFIG_SCALER_BEFORE_BOUNDARY["scaler"],
        "heavy": _CONFIG_SCALER_BEFORE_BOUNDARY["heavy"],
        "light": {
            "transform": {
                "_target_": "test.transforms.base.conftest.DummyStatelessTransform"
            },
            "metadata": {
                "apply_to": "features",
                "assign_to": "features",
                "extra_param": "changed",
            },
        },
    }

    def test_scaler_is_fitted_after_boundary_restore(
        self, cache_dir, library_dir, datasource
    ):
        """
        After restoring from a boundary cache the MinMaxScalerSklearn (fitted before
        the boundary) must have its sklearn scaler in a fitted state.
        Without the fix this raises sklearn.exceptions.NotFittedError.
        """
        manager1 = ConfigTransformManager(
            transforms_config=self._CONFIG_SCALER_BEFORE_BOUNDARY
        )
        manager2 = ConfigTransformManager(
            transforms_config=self._CONFIG_LIGHT_CHANGED
        )

        # Run 1: full pipeline — writes boundary (after "heavy") + preprocessed.
        preprocessor1 = PreProcessor(datasource=datasource, transforms=manager1)
        preprocessor1.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=True,
        )

        # Run 2: "light" changed → preprocessed cache miss, boundary hit.
        # The scaler (before the boundary) must be restored with its fitted state.
        preprocessor2 = PreProcessor(datasource=datasource, transforms=manager2)
        preprocessor2.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=True,
        )

        restored_manager = preprocessor2.get_cached_transform_manager()
        inverter = restored_manager.get_inverter_for_key("target")
        assert inverter is not None, "No inverter found for key 'target'"

        # check_is_fitted raises NotFittedError if the sklearn scaler was not restored.
        check_is_fitted(inverter.scaler)


# -----------------------------------------------------------------------------
# Boundary bug regression: post-boundary tail instance isolation
# -----------------------------------------------------------------------------

# _ScalingTransform is defined at module level so it is importable by Hydra.
_SCALING_TRANSFORM_TARGET = (
    "test.transforms.base.conftest.ParametrizedScalingTransform"
)


def _scaling_config(factor: float) -> dict:
    """Config for [t1(×2) → heavy(cache_point, ×2) → light(×factor)]."""
    return {
        "t1": {
            "transform": {
                "_target_": "test.transforms.base.conftest.DummyStatelessTransform"
            },
            "metadata": {"apply_to": "features", "assign_to": "features"},
        },
        "heavy": {
            "transform": {
                "_target_": "test.transforms.base.conftest.DummyStatelessTransform"
            },
            "metadata": {
                "apply_to": "features",
                "assign_to": "features",
                "cache_point": True,
            },
        },
        "light": {
            "transform": {
                "_target_": _SCALING_TRANSFORM_TARGET,
                "factor": factor,
            },
            "metadata": {"apply_to": "features", "assign_to": "features"},
        },
    }


class TestBoundaryTailInstanceIsolation:
    """
    Regression tests for two related boundary-cache bugs:

    Bug 1 (save): boundary metadata stored the full ConfigTransformManager
        (including post-boundary tabularizers with run-specific config).  When
        a second run with a different post-boundary config hit the boundary and
        restored transform instances, it received stale instances from the
        boundary-save run instead of its own freshly instantiated ones.

    Bug 2 (restore): even if saves were limited to pre-boundary transforms,
        the restore loop blindly overwrote ALL matching names in current_dts,
        including post-boundary ones.

    Both are now fixed.  These tests verify:
      (a) The boundary cache metadata only contains pre-boundary transforms.
      (b) A run that restores from boundary uses its OWN post-boundary
          transform instances (correct output), not the stale ones saved with
          the boundary.
      (c) use_boundary_cache=False bypasses boundary restore entirely.
    """

    def test_boundary_cache_saves_only_pre_boundary_transforms(
        self, cache_dir, library_dir, datasource
    ):
        """Boundary metadata must NOT contain post-boundary ('light') transform."""
        manager = ConfigTransformManager(transforms_config=_scaling_config(factor=2.0))
        preprocessor = PreProcessor(datasource=datasource, transforms=manager)
        preprocessor.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=True,
        )

        boundary_config = {
            "datasource": ensure_serializable(datasource.get_cache_fingerprint()),
            "transforms": manager.get_config_up_to_and_including("heavy"),
        }
        boundary_key = compute_cache_key(
            config=boundary_config,
            library_dir=[library_dir, library_dir],
            extensions=[".py"],
        )
        cache = FileSystemCache()
        _, saved = cache.load_data(cache_dir, stage="boundary", cache_key=boundary_key)

        raw = saved["transforms"]
        saved_dts = raw.get_transforms() if hasattr(raw, "get_transforms") else raw

        assert "t1" in saved_dts, "pre-boundary transform 't1' must be in boundary metadata"
        assert "heavy" in saved_dts, "boundary transform 'heavy' must be in boundary metadata"
        assert "light" not in saved_dts, (
            "post-boundary transform 'light' must NOT be saved in boundary metadata "
            "(its config is run-specific and must not corrupt future runs)"
        )

    def test_boundary_restore_uses_current_run_tail_instances(
        self, cache_dir, library_dir, datasource
    ):
        """
        Run 2 (factor=4) restores from the boundary left by Run 1 (factor=2).
        The 'light' transform in Run 2 must use factor=4 (its own instance),
        not factor=2 (the stale instance from the boundary-save run).

        Data flow:
          original → t1(×2) → heavy(×2) = ×4 at boundary
          Run 1 tail: light(×2) → final = ×8
          Run 2 tail: light(×4) → final should be ×16, not ×8
        """
        rng = np.random.default_rng(0)
        original_train = rng.standard_normal((20, 3))

        # Run 1: full pipeline with factor=2 — writes boundary + preprocessed.
        manager1 = ConfigTransformManager(transforms_config=_scaling_config(factor=2.0))
        preprocessor1 = PreProcessor(datasource=datasource, transforms=manager1)
        preprocessor1.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=True,
        )

        # Run 2: post-boundary 'light' changed to factor=4.
        # Preprocessed cache misses (different config), boundary is hit.
        manager2 = ConfigTransformManager(transforms_config=_scaling_config(factor=4.0))
        preprocessor2 = PreProcessor(datasource=datasource, transforms=manager2)
        result2 = preprocessor2.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=True,
            use_boundary_cache=True,
        )

        from picid.data.data_objects import SplitViewPolicy
        split2 = result2.to_split_dict(SplitViewPolicy.KEEP_UNIT_LISTS)
        train_features = np.concatenate(split2["train"]["features"], axis=0)

        # With the fix:  original × t1(2) × heavy(2) × light(4) = ×16
        # Before the fix: original × t1(2) × heavy(2) × light(2) = ×8  (wrong)
        datasource_train = np.concatenate(
            datasource.get_data().features["train"], axis=0
        )
        expected = datasource_train * 2 * 2 * 4  # t1 × heavy × light(run2)
        np.testing.assert_array_almost_equal(
            train_features,
            expected,
            err_msg="Run 2 must use its own 'light' transform (factor=4), not the stale factor=2 from the boundary",
        )

    def test_use_boundary_cache_false_forces_full_recompute(
        self, cache_dir, library_dir, datasource
    ):
        """With use_boundary_cache=False the pipeline must skip boundary restore and
        rerun ALL transforms from the loaded/split data regardless of what is cached."""
        manager1 = ConfigTransformManager(transforms_config=_scaling_config(factor=2.0))
        preprocessor1 = PreProcessor(datasource=datasource, transforms=manager1)
        result1 = preprocessor1.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=True,
        )

        # Change light factor; boundary would be valid but must NOT be restored.
        manager2 = ConfigTransformManager(transforms_config=_scaling_config(factor=4.0))
        preprocessor2 = PreProcessor(datasource=datasource, transforms=manager2)
        result2 = preprocessor2.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=False,
            use_boundary_cache=False,
        )

        from picid.data.data_objects import SplitViewPolicy
        split2 = result2.to_split_dict(SplitViewPolicy.KEEP_UNIT_LISTS)
        train_features2 = np.concatenate(split2["train"]["features"], axis=0)

        datasource_train = np.concatenate(
            datasource.get_data().features["train"], axis=0
        )
        # Full recompute with factor=4: ×2 × ×2 × ×4 = ×16
        expected = datasource_train * 2 * 2 * 4
        np.testing.assert_array_almost_equal(train_features2, expected)

    def test_pre_boundary_stateful_transforms_still_restored(
        self, cache_dir, library_dir, datasource
    ):
        """Fixing the tail-isolation bug must not regress stateful pre-boundary
        transforms: scalers fitted before the boundary must still have their
        fitted state after restoration (guards against over-restricting the restore)."""
        config = {
            "scaler": {
                "transform": {
                    "_target_": "picid.transforms.base_transforms.scaler.MinMaxScalerSklearn"
                },
                "metadata": {
                    "apply_to": "target",
                    "assign_to": "target",
                    "fit_on": "train",
                },
            },
            "heavy": {
                "transform": {
                    "_target_": "test.transforms.base.conftest.DummyStatelessTransform"
                },
                "metadata": {
                    "apply_to": "features",
                    "assign_to": "features",
                    "cache_point": True,
                },
            },
            "light": {
                "transform": {
                    "_target_": _SCALING_TRANSFORM_TARGET,
                    "factor": 3.0,
                },
                "metadata": {"apply_to": "features", "assign_to": "features"},
            },
        }
        config_light_changed = {
            **config,
            "light": {
                "transform": {
                    "_target_": _SCALING_TRANSFORM_TARGET,
                    "factor": 5.0,
                },
                "metadata": {"apply_to": "features", "assign_to": "features"},
            },
        }

        manager1 = ConfigTransformManager(transforms_config=config)
        preprocessor1 = PreProcessor(datasource=datasource, transforms=manager1)
        preprocessor1.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=True,
        )

        manager2 = ConfigTransformManager(transforms_config=config_light_changed)
        preprocessor2 = PreProcessor(datasource=datasource, transforms=manager2)
        preprocessor2.pipeline(
            data_cache_path=cache_dir,
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
            save_boundary_caches=True,
        )

        restored_manager = preprocessor2.get_cached_transform_manager()
        inverter = restored_manager.get_inverter_for_key("target")
        assert inverter is not None
        check_is_fitted(inverter.scaler)


# -----------------------------------------------------------------------------
# Flag interaction tests: use_cache_after_transfroms × use_cache_after_boundary
# -----------------------------------------------------------------------------


def _run_pipeline(
    datasource,
    manager,
    cache_dir,
    library_dir,
    *,
    cache_preprocessed: bool = True,
    use_boundary_cache: bool = True,
    save_boundary_caches: bool = True,
):
    """Helper: run PreProcessor.pipeline() with the given flag combination."""
    preprocessor = PreProcessor(datasource=datasource, transforms=manager)
    result = preprocessor.pipeline(
        data_cache_path=cache_dir,
        data_library_part_path=library_dir,
        transform_library_part_path=library_dir,
        cache_preprocessed=cache_preprocessed,
        save_boundary_caches=save_boundary_caches,
        use_boundary_cache=use_boundary_cache,
    )
    return result, preprocessor


class TestCacheFlagInteractions:
    """
    Tests for the two caching flags and their interactions.

    Config keys → pipeline arguments:
      use_cache_after_transfroms        → cache_preprocessed
      use_cache_after_boundary_conditions → use_boundary_cache

    ┌──────────────────────┬───────────────────┬────────────────────────────────────────────────────────────────┐
    │ cache_preprocessed   │ use_boundary_cache│ Behaviour                                                      │
    ├──────────────────────┼───────────────────┼────────────────────────────────────────────────────────────────┤
    │ True                 │ True              │ Full caching. Second run with same config hits preprocessed.    │
    │                      │                   │ Preprocessed miss + valid boundary → only tail transforms run. │
    ├──────────────────────┼───────────────────┼────────────────────────────────────────────────────────────────┤
    │ True                 │ False             │ Preprocessed cache hit still served normally.                  │
    │                      │                   │ Preprocessed miss → full transform chain from stage-1 data;    │
    │                      │                   │ boundary is ignored even if valid on disk.                     │
    ├──────────────────────┼───────────────────┼────────────────────────────────────────────────────────────────┤
    │ False                │ (irrelevant)      │ DirectPipelineRunner used; no preprocessed or boundary cache   │
    │                      │                   │ is written or read. Every run recomputes from scratch.         │
    └──────────────────────┴───────────────────┴────────────────────────────────────────────────────────────────┘

    Test mapping:
      both_enabled_second_run_hits_preprocessed          → (True,  True)  same config: preprocessed hit
      both_enabled_light_changed_uses_boundary           → (True,  True)  different light: boundary used
      boundary_disabled_preprocessed_hit_still_works     → (True,  False) preprocessed hit unaffected
      boundary_disabled_preprocessed_miss_runs_full_chain→ (True,  False) preprocessed miss: full chain
      boundary_disabled_no_boundary_restore_log          → (True,  False) skip log emitted, no restore
      cache_preprocessed_false_no_cache_written          → (False, *)     nothing written to disk
      cache_preprocessed_false_two_runs_same_result      → (False, *)     two direct runs match
    """

    # ------------------------------------------------------------------
    # cache_preprocessed=True, use_boundary_cache=True (default)
    # ------------------------------------------------------------------

    def test_both_enabled_second_run_hits_preprocessed(
        self, cache_dir, library_dir, datasource, manager_with_cache_point
    ):
        """Same config twice: second run loads from preprocessed cache (no transforms run)."""
        r1, _ = _run_pipeline(
            datasource, manager_with_cache_point, cache_dir, library_dir,
            cache_preprocessed=True, use_boundary_cache=True,
        )
        r2, _ = _run_pipeline(
            datasource, manager_with_cache_point, cache_dir, library_dir,
            cache_preprocessed=True, use_boundary_cache=True,
        )
        _assert_containers_equal(r1, r2)
        # Preprocessed dir must exist
        assert (Path(cache_dir) / "preprocessed").exists()

    def test_both_enabled_light_changed_uses_boundary(
        self, cache_dir, library_dir, datasource, manager_with_cache_point, manager_light_changed
    ):
        """Preprocessed miss + boundary hit: only the light tail transform is re-run."""
        _run_pipeline(
            datasource, manager_with_cache_point, cache_dir, library_dir,
            cache_preprocessed=True, use_boundary_cache=True,
        )
        r2, _ = _run_pipeline(
            datasource, manager_light_changed, cache_dir, library_dir,
            cache_preprocessed=True, use_boundary_cache=True,
        )
        # Result must be a valid container
        assert r2 is not None
        assert {"features", "target"} <= set(r2.keys())
        # Boundary dir must have been written
        assert (Path(cache_dir) / "boundary").exists()

    # ------------------------------------------------------------------
    # cache_preprocessed=True, use_boundary_cache=False
    # ------------------------------------------------------------------

    def test_boundary_disabled_preprocessed_hit_still_works(
        self, cache_dir, library_dir, datasource, manager_with_cache_point
    ):
        """Even with use_boundary_cache=False, a preprocessed cache HIT is served normally."""
        r1, _ = _run_pipeline(
            datasource, manager_with_cache_point, cache_dir, library_dir,
            cache_preprocessed=True, use_boundary_cache=True,
        )
        # Second run: same config, boundary disabled — preprocessed still hits
        r2, _ = _run_pipeline(
            datasource, manager_with_cache_point, cache_dir, library_dir,
            cache_preprocessed=True, use_boundary_cache=False,
        )
        _assert_containers_equal(r1, r2)

    def test_boundary_disabled_preprocessed_miss_runs_full_chain(
        self, cache_dir, library_dir, datasource
    ):
        """Preprocessed miss + use_boundary_cache=False: all transforms run from stage-1 data.

        Specifically: the tail transform from Run 2 (factor=4) must be applied,
        not the stale boundary-saved instance from Run 1 (factor=2).
        """
        manager1 = ConfigTransformManager(transforms_config=_scaling_config(factor=2.0))
        manager2 = ConfigTransformManager(transforms_config=_scaling_config(factor=4.0))

        _run_pipeline(
            datasource, manager1, cache_dir, library_dir,
            cache_preprocessed=True, use_boundary_cache=True, save_boundary_caches=True,
        )

        # Run 2: boundary is valid but use_boundary_cache=False → full chain from stage-1
        r2, _ = _run_pipeline(
            datasource, manager2, cache_dir, library_dir,
            cache_preprocessed=True, use_boundary_cache=False, save_boundary_caches=False,
        )

        from picid.data.data_objects import SplitViewPolicy
        split2 = r2.to_split_dict(SplitViewPolicy.KEEP_UNIT_LISTS)
        train_features = np.concatenate(split2["train"]["features"], axis=0)

        datasource_train = np.concatenate(datasource.get_data().features["train"], axis=0)
        # Full chain with factor=4: t1(×2) × heavy(×2) × light(×4) = ×16
        np.testing.assert_array_almost_equal(train_features, datasource_train * 16)

    def test_boundary_disabled_no_boundary_restore_log(
        self, cache_dir, library_dir, datasource, manager_with_cache_point, manager_light_changed, caplog
    ):
        """use_boundary_cache=False must emit the skip log message and not restore from boundary."""
        import logging
        _run_pipeline(
            datasource, manager_with_cache_point, cache_dir, library_dir,
            cache_preprocessed=True, use_boundary_cache=True,
        )
        with caplog.at_level(logging.INFO, logger="picid.data.preprocessing.pipeline_runners"):
            _run_pipeline(
                datasource, manager_light_changed, cache_dir, library_dir,
                cache_preprocessed=True, use_boundary_cache=False,
            )
        assert any(
            "use_cache_after_boundary_conditions=False" in record.message
            for record in caplog.records
        ), "Expected skip log when use_boundary_cache=False"
        assert not any(
            "Restored from boundary cache" in record.message
            for record in caplog.records
        ), "Must NOT restore from boundary when use_boundary_cache=False"

    # ------------------------------------------------------------------
    # cache_preprocessed=False (DirectPipelineRunner, no caching at all)
    # ------------------------------------------------------------------

    def test_cache_preprocessed_false_no_cache_written(
        self, tmp_path, datasource, manager_with_cache_point
    ):
        """cache_preprocessed=False uses DirectPipelineRunner: nothing persisted."""
        cache_dir = str(tmp_path / "cache")
        library_dir = str(tmp_path / "lib")
        Path(library_dir).mkdir()
        (Path(library_dir) / "dummy.py").write_text("# seed")

        result, _ = _run_pipeline(
            datasource, manager_with_cache_point, cache_dir, library_dir,
            cache_preprocessed=False, use_boundary_cache=True,
        )
        assert result is not None
        assert not Path(cache_dir).exists() or not (Path(cache_dir) / "preprocessed").exists()
        assert not Path(cache_dir).exists() or not (Path(cache_dir) / "boundary").exists()

    def test_cache_preprocessed_false_two_runs_same_result(
        self, datasource, manager_with_cache_point
    ):
        """cache_preprocessed=False: two back-to-back runs (no cache) produce the same data."""
        r1, _ = _run_pipeline(
            datasource, manager_with_cache_point, None, None,
            cache_preprocessed=False, use_boundary_cache=False,
        )
        r2, _ = _run_pipeline(
            datasource, manager_with_cache_point, None, None,
            cache_preprocessed=False, use_boundary_cache=False,
        )
        _assert_containers_equal(r1, r2)


@pytest.mark.parametrize("first,second", [(0.5, 0.6), (0.6, 0.5)])
@pytest.mark.parametrize("stage", ["preprocessed", "boundary", "loaded"])
def test_cache_respects_requested_time_partition(
    tmp_path, library_dir, monkeypatch, first, second, stage
):
    """Force the lookup down to each tier before changing only the split."""
    from test.data.datasources.base.conftest import InMemorySingleSourceLoader
    from picid.data.split_strategies import TimeSplitter

    shared = tmp_path / "shared"

    def run(ratio, directory):
        loader = InMemorySingleSourceLoader(
            data_splitter=TimeSplitter(
                train=ratio,
                val=0.25,
                seq_len=10,
                pred_len=1,
                create_splits_for=["features", "timestamps", "target"],
            )
        )
        pp = PreProcessor(
            datasource=loader,
            transforms=ConfigTransformManager(
                transforms_config=_TRANSFORM_CONFIG_WITH_CACHE_POINT
            ),
        )
        data = pp.pipeline(
            data_cache_path=str(directory),
            data_library_part_path=library_dir,
            transform_library_part_path=library_dir,
            cache_preprocessed=True,
        )
        return {
            key: np.asarray(data["timestamps"][key][0])[
                data["split_masks"][key][0]
            ].tolist()
            for key in ("train", "val", "test")
        }

    run(first, shared)
    if stage != "preprocessed":
        (shared / "preprocessed").rename(tmp_path / "previous_final")
    if stage == "loaded":
        (shared / "boundary").rename(tmp_path / "previous_boundary")

    start = int(200 * second)
    expected = {
        "train": list(range(start)),
        "val": list(range(start, start + 50)),
        "test": list(range(start + 50, 200)),
    }
    assert run(second, tmp_path / "cold") == expected
    assert run(second, shared) == expected

    def unexpected_load(self):
        pytest.fail("An identical request should reuse cached data")

    monkeypatch.setattr(InMemorySingleSourceLoader, "_load_data", unexpected_load)
    assert run(second, shared) == expected
