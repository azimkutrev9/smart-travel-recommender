from pathlib import Path
import pandas as pd
import streamlit as st

from src.preprocessing import TravelKnowledgeVectorizer
from src.recommender import SmartTravelRecommender

st.set_page_config(
    page_title="Smart Travel Recommender",
    page_icon="🧭",
    layout="wide",
)

TRAVEL_TYPE_LABELS = {
    "Културен туризъм": "cultural",
    "Плажна почивка": "beach",
    "Приключения и планина": "adventure",
    "Градски уикенд (City Break)": "city_break",
    "Природа и релакс": "nature",
}

SEASON_LABELS = {
    "Пролет": "spring",
    "Лято": "summer",
    "Есен": "autumn",
    "Зима": "winter",
}

REGION_LABELS = {
    "Без предпочитание (Всички региони)": "Any",
    "Южна Европа": "Southern Europe",
    "Западна Европа": "Western Europe",
    "Централна Европа": "Central Europe",
    "Източна Европа": "Eastern Europe",
    "Северна Европа": "Northern Europe",
    "Близък изток": "Middle East",
    "Източна Азия": "East Asia",
    "Югоизточна Азия": "Southeast Asia",
    "Южна Азия": "South Asia",
    "Северна Америка": "North America",
    "Южна Америка": "South America",
    "Централна Америка": "Central America",
    "Африка": "Africa",
}

POPULAR_INTERESTS = [
    "history",
    "museums",
    "architecture",
    "gastronomy",
    "beach",
    "sea",
    "mountains",
    "hiking",
    "nightlife",
    "nature",
    "budget",
    "luxury",
    "art",
    "temples",
    "adventure",
]


@st.cache_resource
def load_recommender() -> SmartTravelRecommender:
    data_path = Path(__file__).parent / "data" / "destinations.csv"
    df = pd.read_csv(data_path)
    vectorizer = TravelKnowledgeVectorizer(max_tag_features=40)
    return SmartTravelRecommender(df=df, vectorizer=vectorizer)


def main() -> None:
    recommender = load_recommender()

    st.title("🧭 Smart Travel Recommender")
    st.caption(
        "Интелигентна система за туристически препоръки чрез векторно моделиране на знания, "
        "Random Forest класификация и претеглено косинусово сходство."
    )

    # --- Странична лента с потребителски критерии и тегла ---
    with st.sidebar:
        st.header("1. Твоите критерии")

        daily_budget = st.slider(
            "Целеви дневен бюджет (€ / ден)",
            min_value=40,
            max_value=300,
            value=110,
            step=5,
        )

        duration_days = st.slider(
            "Продължителност на пътуването (дни)",
            min_value=2,
            max_value=10,
            value=4,
        )

        selected_type_label = st.selectbox(
            "Стил на пътуване",
            options=list(TRAVEL_TYPE_LABELS.keys()),
        )

        selected_season_label = st.selectbox(
            "Предпочитан сезон",
            options=list(SEASON_LABELS.keys()),
        )

        selected_region_label = st.selectbox(
            "Регион",
            options=list(REGION_LABELS.keys()),
        )

        selected_tags = st.multiselect(
            "Ключови интереси (тагове)",
            options=POPULAR_INTERESTS,
            default=["history", "gastronomy", "architecture"],
        )

        custom_tags = st.text_input(
            "Допълнителни ключови думи (на английски)",
            placeholder="напр. skiing, castles, diving",
        )

        st.divider()
        st.header("2. Приоритет на критериите (Тегла)")

        w_budget = st.slider("Важност на бюджета", 0.5, 3.0, 2.0, 0.5)
        w_type = st.slider("Важност на стила на пътуване", 0.5, 3.0, 2.0, 0.5)
        w_season = st.slider("Важност на сезона", 0.5, 3.0, 1.5, 0.5)
        w_duration = st.slider("Важност на броя дни", 0.5, 3.0, 1.0, 0.5)
        w_tags = st.slider("Важност на интересите (TF-IDF)", 0.5, 3.0, 1.5, 0.5)

    combined_tags = " ".join(selected_tags + [custom_tags]).strip()

    query = {
        "avg_daily_budget_eur": daily_budget,
        "ideal_duration_days": duration_days,
        "travel_type": TRAVEL_TYPE_LABELS[selected_type_label],
        "best_season": SEASON_LABELS[selected_season_label],
        "region": REGION_LABELS[selected_region_label],
        "tags": combined_tags,
    }

    weights = {
        "budget": w_budget,
        "duration": w_duration,
        "travel_type": w_type,
        "best_season": w_season,
        "region": 1.5,
        "tags": w_tags,
    }

    output = recommender.recommend(query=query, weights=weights, top_k=5)

    # --- Обобщаващи метрики ---
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Разпознат профил на пътешественика", output["user_profile"])
    with col2:
        st.metric("Целеви общ бюджет", f"{daily_budget * duration_days} €")
    with col3:
        st.metric(
            "Точност на класификатора (CV)",
            f"{recommender.cv_accuracy * 100:.1f}%",
        )

    if output["used_fallback_budget"]:
        st.info(
            "Малко дестинации попадат строго в зададения бюджет за този регион — "
            "показани са най-близките алтернативи от цялата база."
        )

    st.subheader("Топ 5 препоръчани дестинации")

    for rank, item in enumerate(output["recommendations"], start=1):
        with st.container(border=True):
            top_left, top_right = st.columns([3, 1])

            with top_left:
                st.markdown(
                    f"### #{rank} {item['destination']}, {item['country']} "
                    f"(`{item['predicted_profile']}`)"
                )
                st.write(item["description"])

            with top_right:
                st.metric("Съвпадение", f"{item['match_percent']:.1f}%")
                st.progress(min(max(item["match_percent"] / 100.0, 0.0), 1.0))

            m1, m2, m3, m4 = st.columns(4)
            m1.write(f"**Дневен бюджет:** {item['avg_daily_budget_eur']:.0f} €")
            m2.write(f"**Общо ({duration_days} дни):** {item['estimated_total_eur']:.0f} €")
            m3.write(f"**Препоръчан престой:** {item['ideal_duration_days']} дни")
            m4.write(f"**Сезон:** {item['best_season'].capitalize()}")

            st.markdown("**Защо системата избра тази дестинация:**")
            for reason in item["reasons"]:
                st.markdown(f"- {reason}")

    with st.expander("Технически детайли за модела на знанията"):
        st.write(
            f"- **Брой дестинации в базата:** {len(recommender.df)}\n"
            f"- **Размерност на векторното пространство:** {recommender.destination_vectors.shape[1]} признака\n"
            f"- **Използвани алгоритми:** `MinMaxScaler` + допълващо кодиране, `OneHotEncoder`, "
            f"`TfidfVectorizer`, `RandomForestClassifier`, претеглено `Cosine Similarity`"
        )


if __name__ == "__main__":
    main()

