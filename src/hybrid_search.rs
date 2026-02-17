use anyhow::Result;
use chrono::{DateTime, Utc};
use qdrant_client::qdrant::*;
use qdrant_client::Qdrant;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub title: String,
    pub content: String,
    pub category: String,
    pub tags: Vec<String>,
    pub created_at: DateTime<Utc>,
    pub author: String,
    pub url: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ProcessedDocument {
    pub document: Document,
    pub dense_vector: Vec<f32>,
    pub sparse_vector: HashMap<u32, f32>, // BM25-style sparse representation
}

pub struct HybridSearchEngine {
    client: Qdrant,
    collection_name: String,
}

impl HybridSearchEngine {
    pub fn new(client: Qdrant, collection_name: String) -> Self {
        Self {
            client,
            collection_name,
        }
    }

    /// Create a hybrid search collection with both dense and sparse vectors
    pub async fn create_collection(&self) -> Result<()> {
        // Delete existing collection if it exists
        let _ = self.client.delete_collection(&self.collection_name).await;

        let vectors_config = VectorParamsMap {
            map: HashMap::from([
                (
                    "dense".to_string(),
                    VectorParams {
                        size: 384, // MiniLM embedding size
                        distance: Distance::Cosine as i32,
                        hnsw_config: None,
                        quantization_config: None,
                        on_disk: Some(false),
                        datatype: None,
                        multivector_config: None,
                    },
                ),
                (
                    "sparse".to_string(),
                    VectorParams {
                        size: 30000, // Large vocabulary for BM25
                        distance: Distance::Dot as i32,
                        hnsw_config: None,
                        quantization_config: None,
                        on_disk: Some(true), // Store sparse vectors on disk to save memory
                        datatype: None,
                        multivector_config: None,
                    },
                ),
            ]),
        };

        self.client
            .create_collection(
                CreateCollectionBuilder::new(&self.collection_name)
                    .vectors_config(VectorsConfig {
                        config: Some(vectors_config::Config::ParamsMap(vectors_config)),
                    })
                    .optimizers_config(OptimizersConfigDiff {
                        deleted_threshold: Some(0.2),
                        vacuum_min_vector_number: Some(1000),
                        default_segment_number: Some(16), // More segments for better performance
                        max_segment_size: Some(2_000_000), // 2M points per segment
                        memmap_threshold: Some(50_000),
                        indexing_threshold: Some(20_000),
                        flush_interval_sec: Some(30),
                        max_optimization_threads: Some(4),
                        ..Default::default()
                    })
                    .shard_number(4), // Multiple shards for better scalability
            )
            .await?;

        println!("Created hybrid search collection: {}", self.collection_name);
        Ok(())
    }

    /// Create an index for efficient filtering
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

        println!("Created payload indices for efficient filtering");
        Ok(())
    }

    /// Insert documents with both dense and sparse vectors
    pub async fn insert_documents(&self, documents: Vec<ProcessedDocument>) -> Result<()> {
        let points: Vec<PointStruct> = documents
            .into_iter()
            .enumerate()
            .map(|(i, doc)| {
                let mut payload = HashMap::new();
                payload.insert(
                    "title".to_string(),
                    Value {
                        kind: Some(value::Kind::StringValue(doc.document.title.clone())),
                    },
                );
                payload.insert(
                    "content".to_string(),
                    Value {
                        kind: Some(value::Kind::StringValue(doc.document.content.clone())),
                    },
                );
                payload.insert(
                    "category".to_string(),
                    Value {
                        kind: Some(value::Kind::StringValue(doc.document.category.clone())),
                    },
                );
                payload.insert(
                    "tags".to_string(),
                    Value {
                        kind: Some(value::Kind::ListValue(ListValue {
                            values: doc
                                .document
                                .tags
                                .into_iter()
                                .map(|tag| Value {
                                    kind: Some(value::Kind::StringValue(tag)),
                                })
                                .collect(),
                        })),
                    },
                );
                payload.insert(
                    "created_at".to_string(),
                    Value {
                        kind: Some(value::Kind::StringValue(
                            doc.document.created_at.to_rfc3339(),
                        )),
                    },
                );
                payload.insert(
                    "author".to_string(),
                    Value {
                        kind: Some(value::Kind::StringValue(doc.document.author.clone())),
                    },
                );

                if let Some(url) = doc.document.url {
                    payload.insert(
                        "url".to_string(),
                        Value {
                            kind: Some(value::Kind::StringValue(url)),
                        },
                    );
                }

                // Create vectors map with both dense and sparse
                let mut vectors = HashMap::new();

                // Dense vector (MiniLM embeddings)
                vectors.insert(
                    "dense".to_string(),
                    Vector {
                        data: doc.dense_vector,
                        indices: None,
                    },
                );

                // Sparse vector (BM25-style)
                let sparse_indices: Vec<u32> = doc.sparse_vector.keys().cloned().collect();
                let sparse_values: Vec<f32> = doc.sparse_vector.values().cloned().collect();

                vectors.insert(
                    "sparse".to_string(),
                    Vector {
                        data: sparse_values,
                        indices: Some(sparse_indices),
                    },
                );

                PointStruct {
                    id: Some(PointId {
                        point_id_options: Some(point_id::PointIdOptions::Uuid(
                            doc.document.id.clone(),
                        )),
                    }),
                    vectors: Some(Vectors {
                        vectors_options: Some(vectors::VectorsOptions::VectorsMap(
                            NamedVectorsMap { map: vectors },
                        )),
                    }),
                    payload,
                }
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

        println!("Inserted {} documents", points.len());
        Ok(())
    }

    /// Perform hybrid search combining dense, sparse, and filtering
    pub async fn hybrid_search(
        &self,
        query: &str,
        dense_query_vector: Vec<f32>,
        sparse_query_vector: HashMap<u32, f32>,
        category_filter: Option<&str>,
        tags_filter: Option<&[String]>,
        date_range: Option<(DateTime<Utc>, DateTime<Utc>)>,
        limit: usize,
    ) -> Result<Vec<ScoredPoint>> {
        let mut filter_conditions = Vec::new();

        // Category filter
        if let Some(category) = category_filter {
            filter_conditions.push(Condition {
                condition_one_of: Some(condition::ConditionOneOf::Field(FieldCondition {
                    key: "category".to_string(),
                    r#match: Some(Match {
                        match_value: Some(match_::MatchValue::Keyword(category.to_string())),
                    }),
                    range: None,
                    geo_bounding_box: None,
                    geo_radius: None,
                    values_count: None,
                })),
            });
        }

        // Tags filter (any of the specified tags)
        if let Some(tags) = tags_filter {
            if !tags.is_empty() {
                let tag_conditions: Vec<Condition> = tags
                    .iter()
                    .map(|tag| Condition {
                        condition_one_of: Some(condition::ConditionOneOf::Field(FieldCondition {
                            key: "tags".to_string(),
                            r#match: Some(Match {
                                match_value: Some(match_::MatchValue::Keyword(tag.clone())),
                            }),
                            range: None,
                            geo_bounding_box: None,
                            geo_radius: None,
                            values_count: None,
                        })),
                    })
                    .collect();

                filter_conditions.push(Condition {
                    condition_one_of: Some(condition::ConditionOneOf::Filter(Filter {
                        should: tag_conditions,
                        must: Vec::new(),
                        must_not: Vec::new(),
                        min_should: None,
                    })),
                });
            }
        }

        // Date range filter
        if let Some((start_date, end_date)) = date_range {
            filter_conditions.push(Condition {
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
                })),
            });
        }

        // Create filter
        let filter = if !filter_conditions.is_empty() {
            Some(Filter {
                must: filter_conditions,
                should: Vec::new(),
                must_not: Vec::new(),
                min_should: None,
            })
        } else {
            None
        };

        // Prepare hybrid query with fusion
        let dense_query = QueryEnum::Nearest(VectorInput {
            id: Some(vector_input::Id::Dense(DenseVector {
                data: dense_query_vector,
            })),
        });

        let sparse_indices: Vec<u32> = sparse_query_vector.keys().cloned().collect();
        let sparse_values: Vec<f32> = sparse_query_vector.values().cloned().collect();

        let sparse_query = QueryEnum::Nearest(VectorInput {
            id: Some(vector_input::Id::Sparse(SparseVector {
                indices: sparse_indices,
                values: sparse_values,
            })),
        });

        // Use fusion to combine dense and sparse results
        let fusion_query = QueryEnum::Fusion(Fusion {
            queries: vec![
                Query {
                    query: Some(dense_query),
                    filter: filter.clone(),
                    params: None,
                    score_threshold: None,
                    exact: Some(false),
                },
                Query {
                    query: Some(sparse_query),
                    filter: filter.clone(),
                    params: None,
                    score_threshold: None,
                    exact: Some(false),
                },
            ],
        });

        let search_result = self
            .client
            .query(
                QueryPointsBuilder::new(&self.collection_name)
                    .query(Query {
                        query: Some(fusion_query),
                        filter,
                        params: None,
                        score_threshold: Some(0.1), // Minimum relevance threshold
                        exact: Some(false),
                    })
                    .limit(limit as u64)
                    .with_payload(true)
                    .with_vectors(false), // Don't return vectors to save bandwidth
            )
            .await?;

        Ok(search_result.result)
    }
}

/// Simple BM25-style sparse vector generator
pub fn generate_sparse_vector(text: &str, vocab_size: usize) -> HashMap<u32, f32> {
    let mut term_frequencies = HashMap::new();
    let words: Vec<&str> = text.split_whitespace().collect();
    let doc_length = words.len() as f32;

    // Count term frequencies
    for word in &words {
        let word_lower = word.to_lowercase();
        *term_frequencies.entry(word_lower).or_insert(0u32) += 1;
    }

    // Convert to sparse vector (simplified BM25)
    let mut sparse_vector = HashMap::new();
    const K1: f32 = 1.2;
    const B: f32 = 0.75;
    const AVG_DOC_LENGTH: f32 = 200.0; // Assumed average document length

    for (term, tf) in term_frequencies {
        // Simple hash to get term index
        let term_id = (term.chars().map(|c| c as u32).sum::<u32>() % vocab_size as u32) as u32;

        // BM25 score calculation
        let tf_component = (tf as f32 * (K1 + 1.0)) /
            (tf as f32 + K1 * (1.0 - B + B * (doc_length / AVG_DOC_LENGTH)));

        sparse_vector.insert(term_id, tf_component);
    }

    sparse_vector
}

/// Generate mock dense embeddings (replace with actual MiniLM model)
pub fn generate_dense_embedding(text: &str) -> Vec<f32> {
    use rand::{Rng, SeedableRng, rngs::StdRng};

    // In production, this would use an actual MiniLM model
    // For demo purposes, we'll generate random embeddings with some text-based seeds
    let seed = text.chars().map(|c| c as u64).sum::<u64>();
    let mut rng = StdRng::seed_from_u64(seed);

    (0..384)
        .map(|_| rng.gen_range(-1.0..1.0))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sparse_vector_generation() {
        let text = "machine learning artificial intelligence deep neural networks";
        let sparse_vec = generate_sparse_vector(text, 10000);
        assert!(!sparse_vec.is_empty());
        assert!(sparse_vec.values().all(|&v| v > 0.0));
    }

    #[test]
    fn test_dense_embedding_generation() {
        let text = "This is a test document";
        let embedding = generate_dense_embedding(text);
        assert_eq!(embedding.len(), 384);
        assert!(embedding.iter().all(|&v| v >= -1.0 && v <= 1.0));
    }
}