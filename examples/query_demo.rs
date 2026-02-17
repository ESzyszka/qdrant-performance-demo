use anyhow::Result;
use qdrant_client::qdrant::*;
use qdrant_client::Qdrant;
use std::collections::HashMap;

#[tokio::main]
async fn main() -> Result<()> {
    println!("🔍 Qdrant Query Results Demo");
    println!("============================\n");

    let client = Qdrant::from_url("http://localhost:6334").build()?;
    let collection_name = "hybrid_search_scale";

    // Check if collection exists and has data
    let collection_info = client.collection_info(collection_name).await?;
    let point_count = collection_info.result.unwrap().points_count.unwrap_or(0);
    println!("📊 Collection '{}' contains {} documents\n", collection_name, point_count);

    if point_count == 0 {
        println!("⚠️  No documents found. Please run the main demo first with 'cargo run'");
        return Ok(());
    }

    // Query 1: Simple semantic search
    println!("🔍 Query 1: 'artificial intelligence machine learning'");
    println!("─────────────────────────────────────────────────────");

    let query_embedding = generate_mock_embedding("artificial intelligence machine learning");
    let results1 = client
        .search_points(
            SearchPointsBuilder::new(collection_name, query_embedding, 5)
                .with_payload(true)
                .score_threshold(0.0),
        )
        .await?;

    display_results(&results1.result, 1);

    // Query 2: With category filter
    println!("\n🔍 Query 2: 'database systems' in Technology category");
    println!("──────────────────────────────────────────────────────");

    let query_embedding2 = generate_mock_embedding("database systems performance");
    let results2 = client
        .search_points(
            SearchPointsBuilder::new(collection_name, query_embedding2, 5)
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

    display_results(&results2.result, 2);

    // Query 3: Browse all categories
    println!("\n📋 Available Categories and Sample Documents:");
    println!("────────────────────────────────────────────");

    let all_results = client
        .scroll(
            ScrollPointsBuilder::new(collection_name)
                .limit(50)
                .with_payload(true),
        )
        .await?;

    let mut category_samples: HashMap<String, Vec<String>> = HashMap::new();

    for point in &all_results.result {
        if let Some(category_val) = point.payload.get("category") {
            if let Some(title_val) = point.payload.get("title") {
                if let (Some(value::Kind::StringValue(cat)), Some(value::Kind::StringValue(title))) =
                    (&category_val.kind, &title_val.kind) {
                    category_samples.entry(cat.clone())
                        .or_insert_with(Vec::new)
                        .push(title.clone());
                }
            }
        }
    }

    for (category, titles) in category_samples.iter() {
        println!("\n📂 {} ({} documents):", category, titles.len());
        for (i, title) in titles.iter().take(3).enumerate() {
            println!("   {}. {}", i + 1, title);
        }
        if titles.len() > 3 {
            println!("   ... and {} more", titles.len() - 3);
        }
    }

    Ok(())
}

fn display_results(results: &[ScoredPoint], query_num: usize) {
    if results.is_empty() {
        println!("No results found.");
        return;
    }

    println!("Found {} results:", results.len());
    for (i, result) in results.iter().take(5).enumerate() {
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

        let author = result.payload.get("author")
            .and_then(|v| match &v.kind {
                Some(value::Kind::StringValue(s)) => Some(s),
                _ => None,
            })
            .unwrap_or("Unknown");

        println!("  {}. [Score: {:.3}] {}", i + 1, result.score, title);
        println!("     Category: {} | Author: {}", category, author);
    }
}

fn generate_mock_embedding(text: &str) -> Vec<f32> {
    use rand::{Rng, SeedableRng, rngs::StdRng};
    let seed = text.chars().map(|c| c as u64).sum::<u64>();
    let mut rng = StdRng::seed_from_u64(seed);
    (0..384).map(|_| rng.gen_range(-1.0..1.0)).collect()
}