from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.preprocessing import TravelKnowledgeVectorizer


class SmartTravelRecommender:
    """
    Хибридна препоръчваща система:
    1. Класифицира дестинациите и потребителския профил чрез RandomForestClassifier.
    2. Изчислява претеглено косинусово сходство във векторното пространство.
    3. Генерира обяснения за всяка препоръчана дестинация.
    """

    def __init__(self, df: pd.DataFrame, vectorizer: TravelKnowledgeVectorizer) -> None:
        self.df = df.reset_index(drop=True).copy()
        self.vectorizer = vectorizer
        self.destination_vectors = self.vectorizer.fit_transform(self.df)

        self.classifier = RandomForestClassifier(
            n_estimators=120,
            random_state=42,
        )
        self.cv_accuracy: float = 0.0
        self._train_classifier()

    def _train_classifier(self) -> None:
        """Обучава класификатора върху векторната матрица и изчислява кръстосана валидация."""
        y = self.df["profile_label"]
        min_class_count = int(y.value_counts().min())
        n_splits = min(5, max(2, min_class_count))

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        scores = cross_val_score(
            self.classifier,
            self.destination_vectors,
            y,
            cv=cv,
            scoring="accuracy",
        )
        self.cv_accuracy = float(np.mean(scores))
        self.classifier.fit(self.destination_vectors, y)

    def _build_explanation(self, row: pd.Series, query: Dict[str, Any]) -> List[str]:
        """Генерира конкретни причини защо дадена дестинация е препоръчана."""
        reasons: List[str] = []

        # 1. Анализ на бюджета
        user_budget = float(query["avg_daily_budget_eur"])
        dest_budget = float(row["avg_daily_budget_eur"])
        diff = dest_budget - user_budget
        if diff <= 0:
            reasons.append(
                f"Влиза в бюджета ти ({dest_budget:.0f} €/ден при лимит {user_budget:.0f} €/ден)."
            )
        else:
            reasons.append(
                f"Близо до бюджета ти (+{diff:.0f} €/ден над целевия лимит)."
            )

        # 2. Тип пътуване
        if row["travel_type"] == query["travel_type"]:
            reasons.append("Точно съвпадение с избрания стил на пътуване.")

        # 3. Сезон
        if row["best_season"] == query["best_season"]:
            reasons.append("Идеален сезон за посещение според зададения период.")

        # 4. Продължителност
        day_diff = abs(int(row["ideal_duration_days"]) - int(query["ideal_duration_days"]))
        if day_diff <= 1:
            reasons.append(
                f"Подходяща продължителност ({int(row['ideal_duration_days'])} дни)."
            )

        # 5. Семантични тагове
        user_tags = {
            t.strip().lower()
            for t in str(query.get("tags", "")).replace(",", " ").split()
            if t.strip()
        }
        dest_tags = {
            t.strip().lower()
            for t in str(row["tags"]).replace(",", " ").split()
            if t.strip()
        }
        matched_tags = sorted(user_tags.intersection(dest_tags))
        if matched_tags:
            reasons.append(f"Съвпадащи интереси: {', '.join(matched_tags[:4])}.")

        if not reasons:
            reasons.append("Добър общ баланс между всички зададени критерии.")

        return reasons[:3]

    def recommend(
        self,
        query: Dict[str, Any],
        weights: Dict[str, float],
        top_k: int = 5,
        budget_tolerance: float = 1.20,
    ) -> Dict[str, Any]:
        """
        Връща топ K препоръчани дестинации, предсказания потребителски профил
        и детайлна разбивка на резултатите.
        """
        max_allowed_budget = float(query["avg_daily_budget_eur"]) * budget_tolerance
        mask = self.df["avg_daily_budget_eur"] <= max_allowed_budget

        used_fallback_budget = False
        if int(mask.sum()) >= top_k:
            candidate_df = self.df[mask].reset_index(drop=True)
            candidate_vectors = self.destination_vectors[mask.to_numpy()]
        else:
            candidate_df = self.df.copy()
            candidate_vectors = self.destination_vectors
            used_fallback_budget = True

        user_vector = self.vectorizer.transform_query(query)
        predicted_user_profile = str(self.classifier.predict(user_vector)[0])

        # Ако потребителят е избрал "Any" за регион, задаваме тегло 0 за региона
        effective_weights = weights.copy()
        if query.get("region", "Any") == "Any":
            effective_weights["region"] = 0.0

        weighted_user = self.vectorizer.apply_weights(user_vector, effective_weights)
        weighted_candidates = self.vectorizer.apply_weights(
            candidate_vectors, effective_weights
        )

        similarities = cosine_similarity(weighted_user, weighted_candidates)[0]
        predicted_profiles = self.classifier.predict(candidate_vectors)

        results_df = candidate_df.copy()
        results_df["similarity_score"] = similarities
        results_df["match_percent"] = np.round(similarities * 100, 1)
        results_df["predicted_profile"] = predicted_profiles
        results_df["estimated_total_eur"] = (
            results_df["avg_daily_budget_eur"] * int(query["ideal_duration_days"])
        )

        top_results = (
            results_df.sort_values(by="similarity_score", ascending=False)
            .head(top_k)
            .reset_index(drop=True)
        )

        recommendations: List[Dict[str, Any]] = []
        for _, row in top_results.iterrows():
            recommendations.append(
                {
                    "destination": row["destination"],
                    "country": row["country"],
                    "region": row["region"],
                    "avg_daily_budget_eur": float(row["avg_daily_budget_eur"]),
                    "estimated_total_eur": float(row["estimated_total_eur"]),
                    "ideal_duration_days": int(row["ideal_duration_days"]),
                    "travel_type": row["travel_type"],
                    "best_season": row["best_season"],
                    "tags": row["tags"],
                    "description": row["description"],
                    "match_percent": float(row["match_percent"]),
                    "predicted_profile": row["predicted_profile"],
                    "reasons": self._build_explanation(row, query),
                }
            )

        return {
            "user_profile": predicted_user_profile,
            "used_fallback_budget": used_fallback_budget,
            "recommendations": recommendations,
        }
