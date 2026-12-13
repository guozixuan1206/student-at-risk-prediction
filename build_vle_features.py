
import pandas as pd

# 1. Load course and resource information
courses = pd.read_csv("data/courses.csv")
vle = pd.read_csv("data/vle.csv")

keys = [
    "code_module",
    "code_presentation",
    "id_student"
]

course_keys = ["code_module", "code_presentation"]
site_keys = course_keys + ["id_site"]

# 2. Calculate midterm cut-off
courses["cutoff_day"] = (
    courses["module_presentation_length"] / 2
)

cutoffs = courses[course_keys + ["cutoff_day"]]

# 3. Prepare VLE resource types
resources = vle[site_keys + ["activity_type"]]

# 4. Read large studentVle.csv in chunks
chunks = []

for chunk in pd.read_csv(
    "data/studentVle.csv",
    chunksize=200000
):
    # Add course-specific cut-off
    chunk = chunk.merge(
        cutoffs,
        on=course_keys,
        how="left",
        validate="many_to_one"
    )

    # Keep only activity up to midterm
    chunk = chunk[
        (chunk["date"] >= 0) &
        (chunk["date"] <= chunk["cutoff_day"])
    ].copy()

    # Add resource activity types
    chunk = chunk.merge(
        resources,
        on=site_keys,
        how="left",
        validate="many_to_one"
    )

    chunk["forum_clicks"] = chunk["sum_click"].where(
        chunk["activity_type"] == "forumng", 0
    )

    # Aggregate within this chunk
    grouped = chunk.groupby(keys).agg(
        total_clicks=("sum_click", "sum"),
        forum_clicks=("forum_clicks", "sum")
    ).reset_index()

    chunks.append(grouped)

# 5. Combine chunk results
combined = pd.concat(chunks, ignore_index=True)

click_features = combined.groupby(keys).agg(
    total_clicks=("total_clicks", "sum"),
    forum_clicks=("forum_clicks", "sum")
).reset_index()

# 6. Calculate active days and resource types
# Use sets so values spanning chunks are not double-counted
activity_sets = {}

for chunk in pd.read_csv(
    "data/studentVle.csv",
    chunksize=200000
):
    chunk = chunk.merge(
        cutoffs,
        on=course_keys,
        how="left"
    )

    chunk = chunk[
        (chunk["date"] >= 0) &
        (chunk["date"] <= chunk["cutoff_day"])
    ]

    chunk = chunk.merge(
        resources,
        on=site_keys,
        how="left"
    )

    for key, group in chunk.groupby(keys):
        if key not in activity_sets:
            activity_sets[key] = {
                "days": set(),
                "types": set()
            }

        activity_sets[key]["days"].update(
            group["date"].dropna().unique()
        )

        activity_sets[key]["types"].update(
            group["activity_type"].dropna().unique()
        )

# 7. Convert sets to feature table
activity_rows = []

for key, values in activity_sets.items():
    activity_rows.append({
        "code_module": key[0],
        "code_presentation": key[1],
        "id_student": key[2],
        "active_days": len(values["days"]),
        "resource_types_used": len(values["types"])
    })

activity_features = pd.DataFrame(activity_rows)

# 8. Merge all VLE features
vle_features = click_features.merge(
    activity_features,
    on=keys,
    how="left",
    validate="one_to_one"
)

# 9. Save results
vle_features.to_csv(
    "data/vle_features.csv",
    index=False
)

print("\nVLE feature table shape:")
print(vle_features.shape)

print("\nFirst 5 rows:")
print(vle_features.head())

print("\nMissing values:")
print(vle_features.isnull().sum())

print("\nSaved: data/vle_features.csv")
