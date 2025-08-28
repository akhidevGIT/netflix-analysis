import gradio as gr
import pandas as pd
import plotly.express as px
from gradio_rangeslider import RangeSlider



# Load Netflix dataset (CSV file)
df = pd.read_csv("netflix_titles_nov_2019.csv")

# Preprocess
#df['release_year'] = pd.to_datetime(df['release_year'], errors="coerce").dt.year

df['listed_in'] = df['listed_in'].fillna("")
df['genres'] = df['listed_in'].str.split(", ")

## Rating → Audience Group mapping
rating_map = {
    # Kids / Family
    'TV-Y': 'Kids/Family',
    'TV-Y7': 'Kids/Family',
    'TV-Y7-FV': 'Kids/Family',
    'TV-G': 'Kids/Family',
    'G': 'Kids/Family',

    # Teens
    'PG': 'Teens',
    'PG-13': 'Teens',
    'TV-PG': 'Teens',
    'TV-14': 'Teens',

    # Adults
    'R': 'Adults',
    'NC-17': 'Adults',
    'TV-MA': 'Adults',

    # Unrated
    'NR': 'Unrated',
    'UR': 'Unrated',
}
df['audience_group'] = df['rating'].map(rating_map).fillna("Unrated")

# --- Precompute clean country + genre lists for dropdowns ---

country_options = sorted(df['country'].dropna().str.split(',').explode().str.strip().unique().tolist())

genre_options = sorted(df['genres'].explode().unique().tolist())


# Define a function to preview data
def preview_data(n=5):
    return df.head(n) #return first n rows

# Define a function to overview KPIs
def overview_kpis():
    total_titles = len(df)
    num_movies = int((df["type"] == "Movie").sum())   # cast to int
    num_tvshows = int((df["type"] == "TV Show").sum())
    num_countries = int(df['country'].dropna().str.split(",").explode().str.strip().nunique())
    earliest_year = int(df["release_year"].min())
    latest_year = int(df["release_year"].max())
    missing_values = int(df.isna().sum().sum())

    overview_text = f"""
    ### 📊 Netflix Overview
    - **Total Titles:** {total_titles:,}
    - **Movies:** {num_movies:,}
    - **TV Shows:** {num_tvshows:,}
    - **Unique Countries:** {num_countries:,}
    - **Coverage:** {earliest_year} → {latest_year}
    - **Total Missing Values:** {missing_values:,}
    """
    return overview_text

# Trends function
def trends(country, content_type, year_range):
    dff = df.copy()

    # Filter by country
    if country != "All":
        
        dff = dff.dropna(subset=['country'])
        dff = dff[dff['country'].str.contains(country)]
    
    # Filter by type
    if content_type != "Both":
        dff[dff['type'] == content_type]
    
    # Filter by year_range
    dff = dff[(dff['release_year'] >= year_range[0]) & (dff['release_year'] < year_range[1])]

    
    # Group by release_year
    yearly_counts = dff.groupby("release_year").size().reset_index(name="count")

    # Create Plotly line chart
    fig = px.line(
        yearly_counts,
        x="release_year",
        y="count",
        markers=True,
        title=f"📈 Content Trends ({country}, {content_type})"
    )

    # Return the Plotly figure (Gradio supports Plotly out of the box)
    return fig

# Genres function 
def top_genres(country, content_type, top_n):
    dff = df.copy()

    if country != "All":
        dff = dff.dropna(subset=['country'])
        dff = dff[dff['country'].str.contains(country)]

    if content_type != "Both":
        dff = dff[dff['type'] == content_type]

    # Explode genres
    dff = dff.explode("genres")

    # Count
    genre_counts = (
        dff['genres']
        .value_counts()
        .head(top_n)
        .reset_index(name = 'count')
        
    )
    
    fig = px.bar(genre_counts, x="genres", y="count", text="count",
                 title=f"🎭 Top {top_n} Genres ({country}, {content_type})")
    fig.update_traces(textposition="outside")
    return fig

# Ratings function 
def ratings(country, content_type):
    dff = df.copy()
    if country != "All":
        dff = dff.dropna(subset=['country'])
        dff = dff[dff['country'].str.contains(country)]
    if content_type != "Both":
        dff = dff[dff['type'] == content_type]

    rating_counts = (
        dff['audience_group']
        .value_counts(normalize=True)
        .mul(100)
        .reset_index(name = "percentage")
        )

    fig = px.bar(rating_counts, x="audience_group", y="percentage", text="percentage",
                 title=f"🎯 Audience Group Distribution ({country}, {content_type})")
    fig.update_traces(texttemplate='%{text:.1f}%', textposition="outside")
    return fig

# Countries function
def countries(content_type):
    dff = df.copy()
    if content_type != "Both":
        dff = dff[dff['type'] == content_type]
    dff = dff.assign(country=dff['country'].str.split(", ")).explode("country")
    country_counts = dff['country'].value_counts().reset_index(name = 'count')
    

    fig = px.choropleth(
        country_counts,
        locations="country",
        locationmode="country names",
        color="count",
        hover_name="country",
        color_continuous_scale="Reds",
        title=f"🌍 Netflix Content by Country ({content_type})"
    )
    return fig

# top actors, directors, and collaborations functions.
def top_actors(n=10):
    dff = df.copy()
    actor_counts = (dff['cast'].dropna().str.split(",")
                    .explode().str.strip().value_counts()
                    .head(10).reset_index(name = "count")
                    )
    
    fig = px.bar(actor_counts, x="cast", y="count", text="count",
                 title=f"🎬 Top {n} Actors on Netflix")
    fig.update_traces(textposition="outside")
    return fig


def top_directors(n=10):
    dff = df.copy()
    director_counts = dff['director'].dropna().value_counts().head(n).reset_index(name = 'count')
    
    fig = px.bar(director_counts, x="director", y="count", text="count",
                 title=f"🎬 Top {n} Directors on Netflix")
    fig.update_traces(textposition="outside")
    return fig


def top_collaborations(n=10):
    dff = df.copy()
    dff = dff.assign(actor=dff['cast'].dropna().str.split(", ")).explode("actor")
    collab_counts = (
        dff.groupby(['director', 'actor'])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(n)
    )

    fig = px.bar(collab_counts, x="count", y="actor", color="director",
                 orientation="h", title=f"🤝 Top {n} Director–Actor Collaborations",
                 hover_data=["director"])
    return fig

# Search Function ----
def search_titles(keyword, countries, year_range):
    dff = df.copy()

    

    # keyword filter (title + description)
    if keyword:
        dff = dff[dff[['title', 'description']]
                  .fillna('')
                  .apply(lambda x: keyword.lower() in (x['title'] + ' ' + x['description']).lower(), axis=1)]

    # country filter (multi-select)
    if countries and len(countries) > 0:
        dff = dff.dropna(subset=['country'])
        # handle multi-country cells (explode)
        dff = dff.assign(country=dff['country'].str.split(', '))
        dff = dff.explode('country')
        dff = dff[dff['country'].str.strip().isin(countries)]
    else:
        dff = dff.dropna(subset=['country'])
        dff = dff[dff['country'].str.contains(countries)]

    # Filter by year range
    # Filter by year_range
    dff = dff[(dff['release_year'] >= year_range[0]) & (dff['release_year'] < year_range[1])]
        
    
    return dff[['title', 'type', 'release_year', 'country', 'duration', 'listed_in']].head(20)

# --- NEW Insights Function ---
def generate_insights():
    insights = []

    # 1. Top country
    df_countries = df['country'].dropna().str.split(",").explode().str.strip()
    top_country = df_countries.value_counts().idxmax()
    top_country_pct = round(df_countries.value_counts(normalize=True).max() * 100, 1)
    insights.append(f"🌍 **{top_country}** contributes the most titles ({top_country_pct}%).")

    # 2. Top genre
    df_genres = df['listed_in'].dropna().str.split(",").explode().str.strip()
    top_genre = df_genres.value_counts().idxmax()
    insights.append(f"🎭 The most common genre is **{top_genre}**.")

    # 3. Movies vs TV
    type_counts = df['type'].value_counts(normalize=True) * 100
    top_type = type_counts.idxmax()
    top_type_pct = round(type_counts.max(), 1)
    insights.append(f"📺 Netflix has more **{top_type}** ({top_type_pct}% of content).")

    # 4. Release year trend
    recent = df['release_year'].value_counts().sort_index().tail(5)
    recent_peak = recent.idxmax()
    insights.append(f"📈 Peak releases occurred around **{recent_peak}**.")

    # 5. Audience group balance
    group_counts = df['audience_group'].value_counts(normalize=True) * 100
    top_group = group_counts.idxmax()
    top_group_pct = round(group_counts.max(), 1)
    insights.append(f"👨‍👩‍👧 Audience skew: **{top_group}** dominates with {top_group_pct}% share.")


    return "\n\n".join(insights)




# Create a Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("# 🎬 Netflix EDA Dashboard")
    gr.Markdown("Basic exploratory data analysis of the Netflix dataset")

    with gr.Tab("Preview Data"):
        # Input slider for number of rows to preview from dataset
        rows = gr.Slider(minimum=1, maximum=20, step=1, value=5, label="Number of rows to preview")
        # Output: Dataframe table
        output = gr.Dataframe()
        # Button: on click, preview data
        btn = gr.Button("Show Preview")
        btn.click(preview_data, inputs= rows, outputs=output)
    
    with gr.Tab("Overview KPIs"):
        kpi_output = gr.Markdown()
        btn2 = gr.Button("Show Overview")
        btn2.click(overview_kpis, inputs= None, outputs= kpi_output)
    with gr.Tab("Trends"):
        with gr.Row():
            country = gr.Dropdown(
            ["All"] + sorted(df['country'].dropna().str.split(",").explode().str.strip().unique()),
            label="🌍 Country",
            value="All")

            content_type = gr.Dropdown(
            ["Both", "Movie", "TV Show"],
            label="📺 Content Type",
            value="Both")

            year_range = RangeSlider(minimum=int(df['release_year'].min()),
            maximum=int(df['release_year'].max()), 
            value=(2000, 2020), step=1,
            label="📅 Year Range", interactive=True)
        
        plot = gr.Plot()

        # Connect inputs to function
        run_btn = gr.Button("🔍 Run Analysis")
        run_btn.click(fn=trends, inputs=[country, content_type, year_range], outputs=plot)
    with gr.Tab("Genres"):
        with gr.Row():
            g_country = gr.Dropdown(
                ["All"] + sorted(df['country'].dropna().str.split(', ').explode().unique()),
                label="🌍 Country", value="All"
                )
            g_content_type = gr.Dropdown(["Both", "Movie", "TV Show"],
                label="📺 Content Type", value="Both")
            g_top_n = gr.Slider(5, 20, value=10, step=1, label="🔝 Top N Genres")

        genre_plot = gr.Plot()
        g_run_btn = gr.Button("📊 Show Genres")
        g_run_btn.click(fn=top_genres, inputs=[g_country, g_content_type, g_top_n], outputs=genre_plot)
    with gr.Tab("Ratings"):
        with gr.Row():
            r_country = gr.Dropdown(["All"] + sorted(df['country'].dropna().str.split(', ').explode().unique()),
                        label="🌍 Country", value="All")
            r_content_type = gr.Dropdown(["Both", "Movie", "TV Show"],
                        label="📺 Content Type", value="Both")
        rating_plot = gr.Plot()
        r_run_btn = gr.Button("📊 Show Ratings")
        r_run_btn.click(fn=ratings, inputs=[r_country, r_content_type], outputs=rating_plot)
    with gr.Tab("Countries"):
            c_content_type = gr.Dropdown(["Both", "Movie", "TV Show"],
                                         label="📺 Content Type", value="Both")
            country_plot = gr.Plot()
            c_run_btn = gr.Button("🌍 Show Country Map")
            c_run_btn.click(fn=countries, inputs=[c_content_type], outputs=country_plot)
    
    with gr.Tab("People"):
        with gr.Row():
            n_top = gr.Slider(5, 20, value=10, step=1, label="🔝 Top N")

        actor_plot = gr.Plot()
        director_plot = gr.Plot()
        collab_plot = gr.Plot()
        run_btn = gr.Button("👤 Show People Insights")

        run_btn.click(fn=top_actors, inputs=n_top, outputs=actor_plot)
        run_btn.click(fn=top_directors, inputs=n_top, outputs=director_plot)
        run_btn.click(fn=top_collaborations, inputs=n_top, outputs=collab_plot)

    with gr.Tab("🔍 Search"):
        gr.Markdown("### 🔎 Search Netflix Titles")
        
        with gr.Row():
            with gr.Column(scale=1):
                keyword_in = gr.Textbox(label="Keyword (e.g., Christmas, Love)")
                #genres_in = gr.Dropdown(choices=genre_options, multiselect=True, label="Select Genres")
                countries_in = gr.Dropdown(choices=country_options, multiselect=True, label="Select Countries")
                year_range = RangeSlider(minimum=int(df['release_year'].min()),
                                maximum=int(df['release_year'].max()), 
                                value=(2000, 2020), step=1,
                                label="📅 Year Range", interactive=True)
                search_btn = gr.Button("🔍 Search")

            with gr.Column(scale=2):
                results = gr.DataFrame(headers=["Title", "Type", "Year", "Country", "Rating", "Genres"],
                            interactive=False, label="Matching Titles", wrap=True)
            
        
        search_btn.click(fn=search_titles,
                inputs=[keyword_in, countries_in, year_range],
                outputs=results)
    
    # --- NEW Insights Tab ---
    with gr.Tab("Insights"):
        gr.Markdown("## 📊 Automated Business Insights")
        insight_btn = gr.Button("Generate Insights")
        insight_box = gr.Markdown()
        insight_btn.click(fn=generate_insights, outputs=insight_box)






if __name__ == "__main__":
    demo.launch()
