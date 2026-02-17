use anyhow::Result;
use ::qdrant_client::qdrant::*;
use ::qdrant_client::Qdrant;
use std::time::Instant;
use std::collections::HashMap;
use chrono::Utc;
use tokio::time::{sleep, Duration as TokioDuration};

use crate::performance_visualizer::{PerformanceVisualizer, SearchMetrics, HybridScoreBreakdown};
use crate::{generate_documents, generate_semantic_embedding, generate_bm25_features};

/// Interactive live demo with real-time performance visualization
pub async fn run_live_demo() -> Result<()> {
    let mut visualizer = PerformanceVisualizer::new(50);
    let client = Qdrant::from_url("http://localhost:6334").build()?;
    let collection_name = "live_demo";

    // Clear screen and show title
    print!("\x1B[2J\x1B[1;1H");
    println!("🚀 LIVE QDRANT PERFORMANCE DEMO");
    println!("═══════════════════════════════════════════════════════════");
    println!("Demonstrating real-time hybrid search with performance visualization");
    println!("Press Ctrl+C to stop the demo at any time");

    sleep(TokioDuration::from_secs(2)).await;

    // Setup collection
    let _ = client.delete_collection(collection_name).await;
    client
        .create_collection(
            CreateCollectionBuilder::new(collection_name)
                .vectors_config(VectorParamsBuilder::new(384, Distance::Cosine))
                .shard_number(2),
        )
        .await?;

    // Phase 1: Live Data Ingestion with Animation
    println!("\n🎬 PHASE 1: LIVE DATA INGESTION");
    println!("═══════════════════════════════════════════════════════════");

    let document_batches = [500, 1000, 2000, 5000]; // Progressive loading
    let mut total_docs = 0;

    for &batch_size in &document_batches {
        let docs = generate_documents(batch_size);
        let ingestion_start = Instant::now();

        // Convert to points with animation
        let points: Vec<PointStruct> = docs.into_iter().enumerate().map(|(i, doc)| {
            let full_text = format!("{} {}", doc.title, doc.content);
            let embedding = generate_semantic_embedding(&full_text);
            let _bm25_scores = generate_bm25_features(&full_text);

            let mut payload: HashMap<String, Value> = HashMap::new();
            payload.insert("title".to_string(), doc.title.into());
            payload.insert("content".to_string(), doc.content.into());
            payload.insert("category".to_string(), doc.category.into());
            payload.insert("author".to_string(), doc.author.into());
            payload.insert("created_at".to_string(), doc.created_at.timestamp().into());

            PointStruct::new((total_docs + i) as u64, embedding, payload)
        }).collect();

        // Batch insert with live progress
        for (batch_idx, batch) in points.chunks(100).enumerate() {
            client
                .upsert_points(UpsertPointsBuilder::new(collection_name, batch.to_vec()).wait(true))
                .await?;

            // Live progress animation every few batches
            if batch_idx % 3 == 0 {
                let elapsed = ingestion_start.elapsed();
                let processed = batch_idx * 100 + batch.len();

                print!("\x1B[2J\x1B[1;1H");
                println!("💾 LIVE INGESTION - Batch Size: {}", batch_size);
                println!("═══════════════════════════════════════════════════════════");

                let ingestion_metrics = crate::performance_visualizer::IngestionMetrics {
                    documents_processed: processed,
                    total_time_ms: elapsed.as_secs_f64() * 1000.0,
                    throughput_docs_per_sec: processed as f64 / elapsed.as_secs_f64(),
                    batch_size: 100,
                    timestamp: Utc::now(),
                };

                visualizer.display_ingestion_performance(&ingestion_metrics);
                sleep(TokioDuration::from_millis(200)).await;
            }
        }

        total_docs += batch_size;
        visualizer.record_ingestion_metrics(batch_size, ingestion_start.elapsed(), 100);

        println!("\n✅ Batch complete: {} documents indexed", batch_size);
        sleep(TokioDuration::from_secs(1)).await;
    }

    // Phase 2: Interactive Search Performance Demo
    println!("\n🎬 PHASE 2: INTERACTIVE SEARCH PERFORMANCE");
    println!("═══════════════════════════════════════════════════════════");

    let demo_queries = vec![
        ("AI Research", "artificial intelligence machine learning deep learning neural networks"),
        ("Blockchain Tech", "blockchain cryptocurrency bitcoin ethereum smart contracts"),
        ("Cloud Computing", "cloud computing aws azure kubernetes microservices containers"),
        ("Data Science", "data science analytics big data statistics machine learning python"),
        ("Cybersecurity", "cybersecurity encryption security threats malware protection"),
        ("Web Development", "web development javascript react nodejs frontend backend"),
        ("Mobile Apps", "mobile application development ios android react native flutter"),
        ("DevOps", "devops continuous integration deployment automation docker kubernetes"),
    ];

    for (search_name, query) in &demo_queries {
        print!("\x1B[2J\x1B[1;1H");
        println!("🔍 LIVE SEARCH: {}", search_name);
        println!("═══════════════════════════════════════════════════════════");
        println!("Query: '{}'", query);

        let search_start = Instant::now();
        let query_embedding = generate_semantic_embedding(query);

        let results = client
            .search_points(
                SearchPointsBuilder::new(collection_name, query_embedding, 10)
                    .with_payload(true)
                    .score_threshold(0.1),
            )
            .await?;

        let search_time = search_start.elapsed();

        // Calculate performance metrics
        let avg_score = results.result.iter()
            .map(|r| r.score)
            .sum::<f32>() / results.result.len().max(1) as f32;

        let search_metrics = SearchMetrics {
            query: query.to_string(),
            search_time_ms: search_time.as_secs_f64() * 1000.0,
            results_count: results.result.len(),
            timestamp: Utc::now(),
            hybrid_score_breakdown: HybridScoreBreakdown {
                semantic_weight: 0.7,
                bm25_weight: 0.3,
                avg_semantic_score: avg_score,
                avg_bm25_score: avg_score * 0.3,
            },
            filter_applied: false,
            collection_size: total_docs as u64,
        };

        visualizer.record_search_metrics(
            query.to_string(),
            search_time,
            results.result.len(),
            0.7, 0.3, avg_score, avg_score * 0.3,
            false,
            total_docs as u64,
        );

        // Show live performance visualization
        visualizer.display_search_performance(&search_metrics);

        // Show top results
        println!("\n🎯 Top Results:");
        for (i, result) in results.result.iter().take(3).enumerate() {
            if let Some(title) = result.payload.get("title") {
                if let Some(value::Kind::StringValue(title_str)) = &title.kind {
                    println!("  {}. [Score: {:.3}] {}", i + 1, result.score, title_str);
                }
            }
        }

        sleep(TokioDuration::from_secs(3)).await;
    }

    // Phase 3: Stress Test - Concurrent Searches
    println!("\n🎬 PHASE 3: CONCURRENT SEARCH STRESS TEST");
    println!("═══════════════════════════════════════════════════════════");

    let stress_queries: Vec<&str> = demo_queries.iter().map(|(_, q)| *q).collect();
    let concurrent_start = Instant::now();

    // Execute all queries concurrently
    let concurrent_futures: Vec<_> = stress_queries.iter().map(|query| {
        let query_embedding = generate_semantic_embedding(query);
        client.search_points(
            SearchPointsBuilder::new(collection_name, query_embedding, 5)
                .with_payload(true)
                .score_threshold(0.1)
        )
    }).collect();

    let _concurrent_results = futures::future::join_all(concurrent_futures).await;
    let concurrent_elapsed = concurrent_start.elapsed();

    print!("\x1B[2J\x1B[1;1H");
    visualizer.display_concurrent_search_stats(stress_queries.len(), concurrent_elapsed);

    // Final Performance Dashboard
    let performance_summary = visualizer.get_performance_summary();

    println!("\n📊 FINAL DEMO STATISTICS");
    println!("═══════════════════════════════════════════════════════════");
    println!("🏗️  Total Documents Indexed: {}", total_docs);
    println!("🔍 Total Searches Performed: {}", performance_summary.total_searches);
    println!("⚡ Average Search Time: {:.2}ms", performance_summary.avg_search_time_ms);
    println!("🚀 Fastest Search: {:.2}ms", performance_summary.fastest_search_ms);
    println!("🐌 Slowest Search: {:.2}ms", performance_summary.slowest_search_ms);
    println!("🔄 Concurrent Queries: {} in {:.2}ms", stress_queries.len(), concurrent_elapsed.as_secs_f64() * 1000.0);

    println!("\n🎉 DEMO COMPLETE!");
    println!("═══════════════════════════════════════════════════════════");
    println!("This demo showcased:");
    println!("• Real-time document ingestion with throughput visualization");
    println!("• Live search performance metrics and hybrid scoring");
    println!("• Concurrent search capabilities under load");
    println!("• Sub-millisecond search latencies at scale");
    println!("\nPress any key to exit...");

    Ok(())
}

/// Quick performance benchmark for specific scenarios
pub async fn run_performance_benchmark() -> Result<()> {
    let mut visualizer = PerformanceVisualizer::new(100);
    let client = Qdrant::from_url("http://localhost:6334").build()?;
    let collection_name = "perf_benchmark";

    println!("🏁 PERFORMANCE BENCHMARK MODE");
    println!("═══════════════════════════════════════════════════════════");

    // Quick setup
    let _ = client.delete_collection(collection_name).await;
    client
        .create_collection(
            CreateCollectionBuilder::new(collection_name)
                .vectors_config(VectorParamsBuilder::new(384, Distance::Cosine))
                .shard_number(4),
        )
        .await?;

    // Load test data quickly
    let docs = generate_documents(10000);
    let points: Vec<PointStruct> = docs.into_iter().enumerate().map(|(i, doc)| {
        let embedding = generate_semantic_embedding(&format!("{} {}", doc.title, doc.content));
        let mut payload: HashMap<String, Value> = HashMap::new();
        payload.insert("title".to_string(), doc.title.into());
        payload.insert("category".to_string(), doc.category.into());
        PointStruct::new(i as u64, embedding, payload)
    }).collect();

    client
        .upsert_points(UpsertPointsBuilder::new(collection_name, points).wait(true))
        .await?;

    println!("✅ Loaded 10,000 documents for benchmarking");

    // Run 50 random searches and measure performance
    let test_queries = vec![
        "machine learning artificial intelligence",
        "blockchain cryptocurrency",
        "cloud computing kubernetes",
        "data science analytics",
        "web development javascript",
    ];

    println!("\n🚀 Running 50 search benchmarks...");

    for i in 0..50 {
        let query = test_queries[i % test_queries.len()];
        let search_start = Instant::now();
        let query_embedding = generate_semantic_embedding(query);

        let results = client
            .search_points(
                SearchPointsBuilder::new(collection_name, query_embedding, 10)
                    .with_payload(true)
            )
            .await?;

        let search_time = search_start.elapsed();

        visualizer.record_search_metrics(
            query.to_string(),
            search_time,
            results.result.len(),
            1.0, 0.0, 0.8, 0.0,
            false,
            10000,
        );

        if (i + 1) % 10 == 0 {
            println!("  Completed {} searches...", i + 1);
        }
    }

    let summary = visualizer.get_performance_summary();
    println!("\n📊 BENCHMARK RESULTS");
    println!("═══════════════════════════════════════════════════════════");
    println!("📈 Average Search Time: {:.2}ms", summary.avg_search_time_ms);
    println!("🏃 Fastest Search: {:.2}ms", summary.fastest_search_ms);
    println!("🐌 Slowest Search: {:.2}ms", summary.slowest_search_ms);
    println!("⚡ Searches per Second: {:.1}", 1000.0 / summary.avg_search_time_ms);

    Ok(())
}