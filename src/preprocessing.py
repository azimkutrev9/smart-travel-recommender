from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


@dataclass
class FeatureSlices:
    """Пази началния и крайния индекс на всяка група признаци във вектора."""
    budget: Tuple[int, int]
    duration: Tuple[int, int]
    travel_type: Tuple[int, int]
    best_season: Tuple[int, int]
    region: Tuple[int, int]
    tags: Tuple[int, int]


class TravelKnowledgeVectorizer:
    """
    Преобразува туристически дестинации и потребителски заявки в числови вектори.

    За числовите атрибути (бюджет, продължителност) използва MinMaxScaler,
    следван от двумерно допълващо кодиране [x, 1 - x]. Това гарантира, че
    ниските и високите стойности имат еднаква норма в косинусовото пространство
    и близостта се измерва симетрично.
    """

    def __init__(self, max_tag_features: int = 40) -> None:
        self.budget_scaler = MinMaxScaler()
        self.duration_scaler = MinMaxScaler()
        self.categorical_encoder = OneHotEncoder(
            sparse_output=False,
            handle_unknown="ignore",
        )
        self.tags_vectorizer = TfidfVectorizer(
            max_features=max_tag_features,
            stop_words="english",
        )
        self.slices: FeatureSlices | None = None
        self.is_fitted: bool = False

    @staticmethod
    def _encode_complementary(scaled_col: np.ndarray) -> np.ndarray:
        """Превръща стойност x в [0, 1] в двойка [x, 1 - x] за симетрично косинусово сходство."""
        clipped = np.clip(scaled_col, 0.0, 1.0)
        return np.hstack([clipped, 1.0 - clipped])

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Обучава трансформерите върху набора от дестинации и връща векторната матрица."""
        budget_scaled = self.budget_scaler.fit_transform(df[["avg_daily_budget_eur"]])
        budget_vec = self._encode_complementary(budget_scaled)

        duration_scaled = self.duration_scaler.fit_transform(df[["ideal_duration_days"]])
        duration_vec = self._encode_complementary(duration_scaled)

        cat_cols = ["travel_type", "best_season", "region"]
        cat_vec = self.categorical_encoder.fit_transform(df[cat_cols])

        tags_vec = self.tags_vectorizer.fit_transform(df["tags"].fillna("")).toarray()

        # Изчисляваме точните граници на всяка група признаци във финалния вектор
        idx = 0
        b_slice = (idx, idx + budget_vec.shape[1])
        idx = b_slice[1]

        d_slice = (idx, idx + duration_vec.shape[1])
        idx = d_slice[1]

        n_type = len(self.categorical_encoder.categories_[0])
        n_season = len(self.categorical_encoder.categories_[1])
        n_region = len(self.categorical_encoder.categories_[2])

        type_slice = (idx, idx + n_type)
        idx = type_slice[1]

        season_slice = (idx, idx + n_season)
        idx = season_slice[1]

        region_slice = (idx, idx + n_region)
        idx = region_slice[1]

        tags_slice = (idx, idx + tags_vec.shape[1])

        self.slices = FeatureSlices(
            budget=b_slice,
            duration=d_slice,
            travel_type=type_slice,
            best_season=season_slice,
            region=region_slice,
            tags=tags_slice,
        )
        self.is_fitted = True

        return np.hstack([budget_vec, duration_vec, cat_vec, tags_vec])

    def transform_query(self, query: Dict[str, object]) -> np.ndarray:
        """Преобразува потребителските критерии в единичен числов вектор със същата размерност."""
        if not self.is_fitted or self.slices is None:
            raise RuntimeError("Векторизаторът трябва първо да бъде обучен с fit_transform().")

        query_df = pd.DataFrame(
            [
                {
                    "avg_daily_budget_eur": float(query["avg_daily_budget_eur"]),
                    "ideal_duration_days": float(query["ideal_duration_days"]),
                    "travel_type": str(query["travel_type"]),
                    "best_season": str(query["best_season"]),
                    "region": str(query.get("region", "Any")),
                    "tags": str(query.get("tags", "")),
                }
            ]
        )

        budget_scaled = self.budget_scaler.transform(query_df[["avg_daily_budget_eur"]])
        budget_vec = self._encode_complementary(budget_scaled)

        duration_scaled = self.duration_scaler.transform(query_df[["ideal_duration_days"]])
        duration_vec = self._encode_complementary(duration_scaled)

        cat_vec = self.categorical_encoder.transform(
            query_df[["travel_type", "best_season", "region"]]
        )
        tags_vec = self.tags_vectorizer.transform(query_df["tags"]).toarray()

        return np.hstack([budget_vec, duration_vec, cat_vec, tags_vec])

    def apply_weights(self, matrix: np.ndarray, weights: Dict[str, float]) -> np.ndarray:
        """
        Прилага потребителски тегла върху отделните сегменти от вектора.
        Умножаваме по sqrt(weight), така че при скаларното произведение (u . v)
        приносът на всеки признак да се мащабира линейно с weight.
        """
        if self.slices is None:
            raise RuntimeError("Векторизаторът не е инициализиран.")

        weighted = matrix.copy()
        mapping = {
            "budget": self.slices.budget,
            "duration": self.slices.duration,
            "travel_type": self.slices.travel_type,
            "best_season": self.slices.best_season,
            "region": self.slices.region,
            "tags": self.slices.tags,
        }

        for feature_name, (start, end) in mapping.items():
            w = max(float(weights.get(feature_name, 1.0)), 0.0)
            weighted[:, start:end] *= np.sqrt(w)

        return weighted
