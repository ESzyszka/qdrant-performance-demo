use anyhow::Result;
use chrono::{DateTime, Utc};
use ::qdrant_client::qdrant::*;
use ::qdrant_client::Qdrant;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use rand::{Rng, SeedableRng, rngs::StdRng, thread_rng};
use rand::seq::SliceRandom;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub title: String,
    pub content: String,
    pub category: String,
    pub tags: Vec<String>,
    pub created_at: DateTime<Utc>,
    pub author: String,
}

pub struct HybridSearchDemo {
    client: Qdrant,
    collection_name: String,
}

impl HybridSearchDemo {
    pub fn new(client: Qdrant, collection_name: String) -> Self {
        Self {
            client,
            collection_name,
        }
    }

    /// Create collection optimized for hybrid search at scale
    pub async fn create_collection(&self) -> Result<()> {
        let _ = self.client.delete_collection(&self.collection_name).await;

        self.client
            .create_collection(
                CreateCollectionBuilder::new(&self.collection_name)
                    .vectors_config(VectorParamsBuilder::new(384, Distance::Cosine))
                    .optimizers_config(OptimizersConfigDiff {
                        deleted_threshold: Some(0.2),
                        vacuum_min_vector_number: Some(1000),
                        default_segment_number: Some(16), // More segments for better performance
                        max_segment_size: Some(2_000_000), // 2M points per segment
                        memmap_threshold: Some(50_000),
                        indexing_threshold: Some(20_000),
                        flush_interval_sec: Some(30),
                        max_optimization_threads: None,
                        ..Default::default()
                    })
                    .shard_number(4), // Multiple shards for scalability
            )
            .await?;

        Ok(())
    }

    /// Create payload indices for efficient filtering
    pub async fn create_payload_indices(&self) -> Result<()> {
        let indices = vec![
            ("category", PayloadSchemaType::Keyword),
            ("tags", PayloadSchemaType::Keyword),
            ("created_at", PayloadSchemaType::Datetime),
            ("author", PayloadSchemaType::Keyword),
        ];

        for (field, schema_type) in indices {
            self.client
                .create_field_index(
                    &self.collection_name,
                    field,
                    Some(schema_type as i32),
                    None,
                    None,
                )
                .await?;
        }

        Ok(())
    }

    /// Insert documents with semantic embeddings and metadata for filtering
    pub async fn insert_documents(&self, documents: Vec<Document>) -> Result<()> {
        let points: Vec<PointStruct> = documents
            .into_iter()
            .map(|doc| {
                // Generate semantic embedding (in production: use actual MiniLM/BERT model)
                let full_text = format!("{} {}", doc.title, doc.content);
                let embedding = generate_semantic_embedding(&full_text);

                // Create BM25-style sparse features as metadata
                let bm25_scores = generate_bm25_features(&full_text);

                let mut payload = HashMap::new();
                payload.insert("title".to_string(), doc.title.clone().into());
                payload.insert("content".to_string(), doc.content.clone().into());
                payload.insert("category".to_string(), doc.category.clone().into());
                payload.insert("author".to_string(), doc.author.clone().into());
                payload.insert("created_at".to_string(), doc.created_at.timestamp().into());

                // Store BM25 features for hybrid scoring
                payload.insert("bm25_scores".to_string(),
                    Value { kind: Some(value::Kind::StructValue(
                        Struct {
                            fields: bm25_scores.into_iter()
                                .map(|(k, v)| (k, Value { kind: Some(value::Kind::DoubleValue(v)) }))
                                .collect()
                        }
                    ))});

                // Tags as list
                let tag_values: Vec<Value> = doc.tags.into_iter()
                    .map(|tag| tag.into())
                    .collect();
                payload.insert("tags".to_string(),
                    Value { kind: Some(value::Kind::ListValue(
                        ListValue { values: tag_values }
                    ))});

                PointStruct::new(doc.id, embedding, payload)
            })
            .collect();

        // Batch insert for better performance
        const BATCH_SIZE: usize = 100;
        for batch in points.chunks(BATCH_SIZE) {
            self.client
                .upsert_points(
                    UpsertPointsBuilder::new(&self.collection_name, batch.to_vec()).wait(true),
                )
                .await?;
        }

        Ok(())
    }

    /// Perform hybrid search: semantic similarity + keyword matching + filtering
    pub async fn hybrid_search(
        &self,
        query: &str,
        category_filter: Option<&str>,
        tags_filter: Option<&[String]>,
        date_range: Option<(DateTime<Utc>, DateTime<Utc>)>,
        limit: usize,
    ) -> Result<Vec<ScoredPoint>> {
        // 1. Semantic search with dense vectors
        let query_embedding = generate_semantic_embedding(query);
        let mut conditions = Vec::new();

        // 2. Add filters
        if let Some(category) = category_filter {
            conditions.push(Condition {
                condition_one_of: Some(condition::ConditionOneOf::Field(FieldCondition {
                    key: "category".to_string(),
                    r#match: Some(Match {
                        match_value: Some(r#match::MatchValue::Keyword(category.to_string())),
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
            });
        }

        if let Some(tags) = tags_filter {
            if !tags.is_empty() {
                for tag in tags {
                    conditions.push(Condition {
                        condition_one_of: Some(condition::ConditionOneOf::Field(FieldCondition {
                            key: "tags".to_string(),
                            r#match: Some(Match {
                                match_value: Some(r#match::MatchValue::Keyword(tag.clone())),
                            }),
                            range: None,
                            geo_bounding_box: None,
                            geo_radius: None,
                            values_count: None,
                        })),
                    });
                }
            }
        }

        if let Some((start_date, end_date)) = date_range {
            conditions.push(Condition {
                condition_one_of: Some(condition::ConditionOneOf::Field(FieldCondition {
                    key: "created_at".to_string(),
                    r#match: None,
                    range: Some(Range {
                        gte: Some(start_date.timestamp() as f64),
                        lte: Some(end_date.timestamp() as f64),
                        gt: None,
                        lt: None,
                    }),
                    geo_bounding_box: None,
                    geo_radius: None,
                    values_count: None,
                    datetime_range: None,
                    geo_polygon: None,
                    is_empty: None,
                    is_null: None,
                })),
            });
        }

        let filter = if !conditions.is_empty() {
            Some(Filter {
                must: conditions,
                should: Vec::new(),
                must_not: Vec::new(),
                min_should: None,
            })
        } else {
            None
        };

        // 3. Execute semantic search
        let mut search_builder = SearchPointsBuilder::new(&self.collection_name, query_embedding, limit as u64 * 2)
            .limit(limit as u64 * 2) // Get more results for re-ranking
            .with_payload(true)
            .score_threshold(0.1);

        if let Some(f) = filter {
            search_builder = search_builder.filter(f);
        }

        let semantic_results = self.client.search_points(search_builder).await?;

        // 4. Re-rank with hybrid scoring (semantic + BM25)
        let query_bm25 = generate_bm25_features(query);
        let mut hybrid_results = semantic_results.result;

        // Apply hybrid scoring
        for result in &mut hybrid_results {
            if let Some(bm25_payload) = result.payload.get("bm25_scores") {
                if let Some(value::Kind::StructValue(bm25_struct)) = &bm25_payload.kind {
                    let mut bm25_score = 0.0;
                    for (term, query_weight) in &query_bm25 {
                        if let Some(doc_weight) = bm25_struct.fields.get(term) {
                            if let Some(value::Kind::DoubleValue(weight)) = &doc_weight.kind {
                                bm25_score += query_weight * weight;
                            }
                        }
                    }

                    // Combine semantic and BM25 scores (weighted fusion)
                    result.score = 0.7 * result.score + 0.3 * bm25_score as f32;
                }
            }
        }

        // 5. Re-sort by hybrid score and limit results
        hybrid_results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        hybrid_results.truncate(limit);

        Ok(hybrid_results)
    }
}

/// Generate semantic embeddings (mock MiniLM-style)
pub fn generate_semantic_embedding(text: &str) -> Vec<f32> {
    // In production: use actual transformer model like sentence-transformers/all-MiniLM-L6-v2
    let seed = text.chars().map(|c| c as u64).sum::<u64>();
    let mut rng = StdRng::seed_from_u64(seed);

    (0..384)
        .map(|_| rng.gen_range(-1.0..1.0))
        .collect()
}

/// Generate BM25-style features for keyword matching
pub fn generate_bm25_features(text: &str) -> HashMap<String, f64> {
    let mut features = HashMap::new();
    let words: Vec<&str> = text.split_whitespace().collect();
    let doc_length = words.len() as f64;

    // Count term frequencies
    let mut term_freqs = HashMap::new();
    for word in &words {
        let word_lower = word.to_lowercase();
        *term_freqs.entry(word_lower).or_insert(0) += 1;
    }

    // Calculate BM25 features
    const K1: f64 = 1.2;
    const B: f64 = 0.75;
    const AVG_DOC_LENGTH: f64 = 200.0;

    for (term, tf) in term_freqs {
        let tf_component = (tf as f64 * (K1 + 1.0)) /
            (tf as f64 + K1 * (1.0 - B + B * (doc_length / AVG_DOC_LENGTH)));
        features.insert(term, tf_component);
    }

    features
}

/// Generate sample documents for testing
pub fn generate_sample_documents(count: usize) -> Vec<Document> {
    let mut rng = thread_rng();
    let categories = vec!["Technology", "Science", "Business", "Health", "Education"];
    let authors = vec!["Dr. Smith", "Prof. Johnson", "Alice Brown", "Bob Wilson", "Carol Davis"];
    let tags_pool = vec![
        "ai", "machine-learning", "deep-learning", "neural-networks", "nlp",
        "computer-vision", "data-science", "big-data", "cloud", "kubernetes",
        "microservices", "api", "database", "performance", "security",
        "blockchain", "cryptocurrency", "fintech", "startup", "innovation",
    ];

    let sample_titles = vec![
        "Advanced Machine Learning Techniques for Large-Scale Applications",
        "Deep Learning in Healthcare: Current Applications and Future Prospects",
        "Microservices Architecture: Best Practices and Implementation Strategies",
        "Natural Language Processing: From Theory to Production Systems",
        "Computer Vision in Autonomous Vehicles: Challenges and Solutions",
        "Blockchain Technology: Beyond Cryptocurrency Applications",
        "Cloud Computing Security: Modern Threats and Countermeasures",
        "Data Science at Scale: Tools and Techniques for Big Data Analytics",
        "API Design Patterns for Modern Web Applications",
        "Performance Optimization in Distributed Systems",
    ];

    let sample_content_templates = vec![
        "This paper presents a comprehensive analysis of {} techniques and their applications in real-world scenarios. We demonstrate significant improvements in accuracy and performance through novel algorithmic approaches.",
        "Recent advances in {} have shown promising results across various domains. Our research investigates the practical implications and provides guidelines for implementation in production environments.",
        "The field of {} continues to evolve rapidly, with new methodologies emerging regularly. This work surveys current state-of-the-art approaches and identifies future research directions.",
        "We propose a novel framework for {} that addresses key challenges in scalability and reliability. Experimental results show substantial improvements over existing solutions.",
        "This study examines the impact of {} on modern software systems and provides practical recommendations for adoption. Case studies demonstrate real-world benefits and implementation strategies.",
    ];

    (0..count)
        .map(|i| {
            let category = categories.choose(&mut rng).unwrap();
            let author = authors.choose(&mut rng).unwrap();
            let title = sample_titles.choose(&mut rng).unwrap();
            let content_template = sample_content_templates.choose(&mut rng).unwrap();
            let content = content_template.replace("{}", &category.to_lowercase());

            let tag_count = rng.gen_range(2..=5);
            let tags: Vec<String> = tags_pool
                .choose_multiple(&mut rng, tag_count).cloned()
                .map(|s| s.to_string())
                .collect();

            let days_ago = rng.gen_range(0..365);
            let created_at = Utc::now() - chrono::Duration::days(days_ago as i64);

            Document {
                id: format!("doc_{:06}", i),
                title: title.to_string(),
                content,
                category: category.to_string(),
                tags,
                created_at,
                author: author.to_string(),
            }
        })
        .collect()
}