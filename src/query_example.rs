use anyhow::Result;
use ::qdrant_client::qdrant::*;
use ::qdrant_client::Qdrant;

#[tokio::main]
async fn main() -> Result<()> {
    println!("🔍 Qdrant Query Results Example");
    println!("================================\n");

    let client = Qdrant::from_url("http://localhost:6334").build()?;
    let collection_name = "hybrid_search_scale";

    // Get some sample documents to show actual data
    println!("📋 Sample Documents in Collection:");
    println!("─────────────────────────────────");

    let scroll_result = client
        .scroll(
            ScrollPointsBuilder::new(collection_name)
                .limit(10)
                .with_payload(true)
                .with_vectors(false),
        )
        .await?;

    for (i, point) in scroll_result.result.iter().take(5).enumerate() {
        println!("\n📄 Document {}:", i + 1);

        if let Some(title) = point.payload.get("title") {
            if let Some(value::Kind::StringValue(title_str)) = &title.kind {
                println!("   Title: {}", title_str);
            }
        }

        if let Some(category) = point.payload.get("category") {
            if let Some(value::Kind::StringValue(cat_str)) = &category.kind {
                println!("   Category: {}", cat_str);
            }
        }

        if let Some(author) = point.payload.get("author") {
            if let Some(value::Kind::StringValue(author_str)) = &author.kind {
                println!("   Author: {}", author_str);
            }
        }

        if let Some(tags) = point.payload.get("tags") {
            if let Some(value::Kind::ListValue(list)) = &tags.kind {
                let tag_strings: Vec<String> = list.values.iter()
                    .filter_map(|v| match &v.kind {
                        Some(value::Kind::StringValue(s)) => Some(s.clone()),
                        _ => None,
                    })
                    .collect();
                if !tag_strings.is_empty() {
                    println!("   Tags: [{}]", tag_strings.join(", "));
                }
            }
        }
    }

    // Now perform actual search queries
    println!("\n\n🔍 Search Query Examples:");
    println!("═════════════════════════");

    // Query 1: Simple semantic search
    println!("\n🔍 Query: 'machine learning artificial intelligence'");
    println!("───────────────────────────────────────────────────");
    let query_embedding = generate_mock_embedding("machine learning artificial intelligence");

    let search_result = client
        .search_points(
            SearchPointsBuilder::new(collection_name, query_embedding, 3)
                .with_payload(true)
                .score_threshold(0.0),
        )
        .await?;

    display_search_results(&search_result.result);

    // Query 2: Category filter
    println!("\n🔍 Query: 'data science' in Technology category");
    println!("───────────────────────────────────────────────");
    let query_embedding2 = generate_mock_embedding("data science analytics");

    let search_result2 = client
        .search_points(
            SearchPointsBuilder::new(collection_name, query_embedding2, 3)
                .filter(Filter {
                    must: vec![Condition {
                        condition_one_of: Some(condition::ConditionOneOf::Field(FieldCondition {
                            key: "category".to_string(),
                            r#match: Some(Match {
                                match_value: Some(r#match::MatchValue::Keyword("Technology".to_string())),
                            }),
                            range: None,
                            geo_bounding_box: None,
                            geo_radius: None,
                            values_count: None,
                            datetime_range: None,
                            geo_polygon: None,
                            is_empty: None,
                            is_null: None,
                        })),
                    }],
                    should: Vec::new(),
                    must_not: Vec::new(),
                    min_should: None,
                })
                .with_payload(true)
                .score_threshold(0.0),
        )
        .await?;

    display_search_results(&search_result2.result);

    Ok(())
}

fn display_search_results(results: &[ScoredPoint]) {
    if results.is_empty() {
        println!("   ❌ No results found");
        return;
    }

    println!("   ✅ Found {} results:", results.len());

    for (i, result) in results.iter().enumerate() {
        let title = result.payload.get("title")
            .and_then(|v| match &v.kind {
                Some(value::Kind::StringValue(s)) => Some(s),
                _ => None,
            })
            .unwrap_or("Unknown Title");

        let category = result.payload.get("category")
            .and_then(|v| match &v.kind {
                Some(value::Kind::StringValue(s)) => Some(s),
                _ => None,
            })
            .unwrap_or("Unknown");

        println!("   {}. [Score: {:.4}] {}", i + 1, result.score, title);
        println!("      Category: {}", category);
    }
}

fn generate_mock_embedding(text: &str) -> Vec<f32> {
    use rand::{Rng, SeedableRng, rngs::StdRng};
    let seed = text.chars().map(|c| c as u64).sum::<u64>();
    let mut rng = StdRng::seed_from_u64(seed);
    (0..384).map(|_| rng.gen_range(-1.0..1.0)).collect()
}