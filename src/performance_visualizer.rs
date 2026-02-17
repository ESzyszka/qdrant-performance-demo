use std::time::Duration;
use std::collections::VecDeque;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchMetrics {
    pub query: String,
    pub search_time_ms: f64,
    pub results_count: usize,
    pub timestamp: DateTime<Utc>,
    pub hybrid_score_breakdown: HybridScoreBreakdown,
    pub filter_applied: bool,
    pub collection_size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridScoreBreakdown {
    pub semantic_weight: f32,
    pub bm25_weight: f32,
    pub avg_semantic_score: f32,
    pub avg_bm25_score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestionMetrics {
    pub documents_processed: usize,
    pub total_time_ms: f64,
    pub throughput_docs_per_sec: f64,
    pub batch_size: usize,
    pub timestamp: DateTime<Utc>,
}

pub struct PerformanceVisualizer {
    search_history: VecDeque<SearchMetrics>,
    ingestion_history: VecDeque<IngestionMetrics>,
    max_history_size: usize,
}

impl PerformanceVisualizer {
    pub fn new(max_history_size: usize) -> Self {
        Self {
            search_history: VecDeque::with_capacity(max_history_size),
            ingestion_history: VecDeque::with_capacity(max_history_size),
            max_history_size,
        }
    }

    /// Record search performance metrics
    pub fn record_search_metrics(
        &mut self,
        query: String,
        search_time: Duration,
        results_count: usize,
        semantic_weight: f32,
        bm25_weight: f32,
        avg_semantic_score: f32,
        avg_bm25_score: f32,
        filter_applied: bool,
        collection_size: u64,
    ) {
        let metrics = SearchMetrics {
            query,
            search_time_ms: search_time.as_secs_f64() * 1000.0,
            results_count,
            timestamp: Utc::now(),
            hybrid_score_breakdown: HybridScoreBreakdown {
                semantic_weight,
                bm25_weight,
                avg_semantic_score,
                avg_bm25_score,
            },
            filter_applied,
            collection_size,
        };

        self.search_history.push_back(metrics);
        if self.search_history.len() > self.max_history_size {
            self.search_history.pop_front();
        }
    }

    /// Record ingestion performance metrics
    pub fn record_ingestion_metrics(
        &mut self,
        documents_processed: usize,
        total_time: Duration,
        batch_size: usize,
    ) {
        let total_time_ms = total_time.as_secs_f64() * 1000.0;
        let throughput = documents_processed as f64 / total_time.as_secs_f64();

        let metrics = IngestionMetrics {
            documents_processed,
            total_time_ms,
            throughput_docs_per_sec: throughput,
            batch_size,
            timestamp: Utc::now(),
        };

        self.ingestion_history.push_back(metrics);
        if self.ingestion_history.len() > self.max_history_size {
            self.ingestion_history.pop_front();
        }
    }

    /// Display real-time search performance
    pub fn display_search_performance(&self, current_metrics: &SearchMetrics) {
        println!("\n🔍 REAL-TIME SEARCH PERFORMANCE");
        println!("═══════════════════════════════════════════════════════════");

        // Current query performance
        self.display_current_search_metrics(current_metrics);

        // Performance trends
        if self.search_history.len() > 1 {
            self.display_search_trends();
        }

        // Performance bar chart
        self.display_search_performance_bars(current_metrics);
    }

    fn display_current_search_metrics(&self, metrics: &SearchMetrics) {
        println!("📊 Current Query: '{}'", metrics.query);
        println!("⚡ Search Time: {:.2}ms", metrics.search_time_ms);
        println!("📄 Results Found: {}", metrics.results_count);
        println!("🗂️  Collection Size: {} documents", metrics.collection_size);

        // Hybrid scoring breakdown
        println!("\n🎯 Hybrid Scoring Breakdown:");
        println!("   • Semantic Similarity: {:.1}% (avg score: {:.3})",
                 metrics.hybrid_score_breakdown.semantic_weight * 100.0,
                 metrics.hybrid_score_breakdown.avg_semantic_score);
        println!("   • BM25 Keyword Match: {:.1}% (avg score: {:.3})",
                 metrics.hybrid_score_breakdown.bm25_weight * 100.0,
                 metrics.hybrid_score_breakdown.avg_bm25_score);

        if metrics.filter_applied {
            println!("🔍 Advanced Filters: Applied");
        }

        // Performance category
        let performance_category = match metrics.search_time_ms {
            t if t < 10.0 => ("🚀 LIGHTNING", "green"),
            t if t < 50.0 => ("⚡ FAST", "yellow"),
            t if t < 100.0 => ("👍 GOOD", "blue"),
            _ => ("⏳ SLOW", "red"),
        };
        println!("🏆 Performance: {} ({:.2}ms)", performance_category.0, metrics.search_time_ms);
    }

    fn display_search_trends(&self) {
        if self.search_history.len() < 2 {
            return;
        }

        let recent_searches: Vec<&SearchMetrics> = self.search_history
            .iter()
            .rev()
            .take(5)
            .collect();

        let avg_time: f64 = recent_searches.iter()
            .map(|m| m.search_time_ms)
            .sum::<f64>() / recent_searches.len() as f64;

        let avg_results: f64 = recent_searches.iter()
            .map(|m| m.results_count as f64)
            .sum::<f64>() / recent_searches.len() as f64;

        println!("\n📈 Performance Trends (Last 5 Queries):");
        println!("   • Average Search Time: {:.2}ms", avg_time);
        println!("   • Average Results: {:.1} documents", avg_results);

        // Show trend direction
        if recent_searches.len() >= 2 {
            let latest = recent_searches[0].search_time_ms;
            let previous = recent_searches[1].search_time_ms;
            let trend = if latest < previous { "📉 Improving" }
                       else if latest > previous { "📈 Degrading" }
                       else { "➡️  Stable" };
            println!("   • Trend: {}", trend);
        }
    }

    fn display_search_performance_bars(&self, metrics: &SearchMetrics) {
        println!("\n📊 Performance Visualization:");

        // Search time bar (scale: 0-100ms)
        let time_bar_length = (metrics.search_time_ms.min(100.0) / 100.0 * 30.0) as usize;
        let time_bar = "█".repeat(time_bar_length) + &"░".repeat(30 - time_bar_length);
        println!("   Search Time: [{}] {:.2}ms", time_bar, metrics.search_time_ms);

        // Results count bar (scale: 0-100 results)
        let results_bar_length = (metrics.results_count.min(100) as f64 / 100.0 * 30.0) as usize;
        let results_bar = "█".repeat(results_bar_length) + &"░".repeat(30 - results_bar_length);
        println!("   Results:     [{}] {} docs", results_bar, metrics.results_count);

        // Hybrid score visualization
        let semantic_length = (metrics.hybrid_score_breakdown.semantic_weight * 30.0) as usize;
        let bm25_length = (metrics.hybrid_score_breakdown.bm25_weight * 30.0) as usize;
        println!("   Semantic:    [{}{}] {:.1}%",
                 "█".repeat(semantic_length),
                 "░".repeat(30 - semantic_length),
                 metrics.hybrid_score_breakdown.semantic_weight * 100.0);
        println!("   BM25:        [{}{}] {:.1}%",
                 "█".repeat(bm25_length),
                 "░".repeat(30 - bm25_length),
                 metrics.hybrid_score_breakdown.bm25_weight * 100.0);
    }

    /// Display real-time ingestion performance
    pub fn display_ingestion_performance(&self, current_metrics: &IngestionMetrics) {
        println!("\n💾 REAL-TIME INGESTION PERFORMANCE");
        println!("═══════════════════════════════════════════════════════════");

        self.display_current_ingestion_metrics(current_metrics);
        self.display_ingestion_progress_bar(current_metrics);

        if self.ingestion_history.len() > 1 {
            self.display_ingestion_trends();
        }
    }

    fn display_current_ingestion_metrics(&self, metrics: &IngestionMetrics) {
        println!("📈 Documents Processed: {}", metrics.documents_processed);
        println!("⏱️  Total Time: {:.2}ms", metrics.total_time_ms);
        println!("🚀 Throughput: {:.1} docs/sec", metrics.throughput_docs_per_sec);
        println!("📦 Batch Size: {}", metrics.batch_size);

        // Throughput category
        let throughput_category = match metrics.throughput_docs_per_sec {
            t if t > 1000.0 => ("🚀 BLAZING", "green"),
            t if t > 500.0 => ("⚡ FAST", "yellow"),
            t if t > 100.0 => ("👍 GOOD", "blue"),
            _ => ("⏳ SLOW", "red"),
        };
        println!("🏆 Throughput: {} ({:.1} docs/sec)",
                 throughput_category.0,
                 metrics.throughput_docs_per_sec);
    }

    fn display_ingestion_progress_bar(&self, metrics: &IngestionMetrics) {
        println!("\n📊 Ingestion Visualization:");

        // Throughput bar (scale: 0-1000 docs/sec)
        let throughput_bar_length = (metrics.throughput_docs_per_sec.min(1000.0) / 1000.0 * 40.0) as usize;
        let throughput_bar = "█".repeat(throughput_bar_length) + &"░".repeat(40 - throughput_bar_length);
        println!("   Throughput: [{}] {:.1} docs/sec",
                 throughput_bar,
                 metrics.throughput_docs_per_sec);

        // Progress indicator (animated)
        let animation_chars = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
        let char_index = (metrics.documents_processed / 10) % animation_chars.len();
        println!("   Processing: {} {} documents indexed",
                 animation_chars[char_index],
                 metrics.documents_processed);
    }

    fn display_ingestion_trends(&self) {
        let recent_ingestions: Vec<&IngestionMetrics> = self.ingestion_history
            .iter()
            .rev()
            .take(3)
            .collect();

        let avg_throughput: f64 = recent_ingestions.iter()
            .map(|m| m.throughput_docs_per_sec)
            .sum::<f64>() / recent_ingestions.len() as f64;

        println!("\n📈 Ingestion Trends:");
        println!("   • Average Throughput: {:.1} docs/sec", avg_throughput);

        if recent_ingestions.len() >= 2 {
            let latest = recent_ingestions[0].throughput_docs_per_sec;
            let previous = recent_ingestions[1].throughput_docs_per_sec;
            let improvement = ((latest - previous) / previous) * 100.0;

            let trend_indicator = if improvement > 5.0 {
                format!("📈 +{:.1}%", improvement)
            } else if improvement < -5.0 {
                format!("📉 {:.1}%", improvement)
            } else {
                "➡️  Stable".to_string()
            };
            println!("   • Trend: {}", trend_indicator);
        }
    }

    /// Display concurrent search performance (for multiple simultaneous queries)
    pub fn display_concurrent_search_stats(&self, concurrent_queries: usize, total_time: Duration) {
        println!("\n🔄 CONCURRENT SEARCH PERFORMANCE");
        println!("═══════════════════════════════════════════════════════════");
        println!("🔢 Concurrent Queries: {}", concurrent_queries);
        println!("⏱️  Total Execution Time: {:.2}ms", total_time.as_secs_f64() * 1000.0);
        println!("⚡ Queries per Second: {:.1}",
                 concurrent_queries as f64 / total_time.as_secs_f64());

        // Concurrency efficiency bar
        let ideal_time_per_query = 10.0; // ms
        let actual_time_per_query = (total_time.as_secs_f64() * 1000.0) / concurrent_queries as f64;
        let efficiency = (ideal_time_per_query / actual_time_per_query).min(1.0);
        let efficiency_bar_length = (efficiency * 40.0) as usize;
        let efficiency_bar = "█".repeat(efficiency_bar_length) + &"░".repeat(40 - efficiency_bar_length);

        println!("🎯 Concurrency Efficiency: [{}] {:.1}%",
                 efficiency_bar,
                 efficiency * 100.0);
    }

    /// Get recent performance statistics
    pub fn get_performance_summary(&self) -> PerformanceSummary {
        let recent_searches: Vec<&SearchMetrics> = self.search_history
            .iter()
            .rev()
            .take(10)
            .collect();

        let avg_search_time = if !recent_searches.is_empty() {
            recent_searches.iter().map(|m| m.search_time_ms).sum::<f64>()
                / recent_searches.len() as f64
        } else {
            0.0
        };

        let total_searches = self.search_history.len();
        let total_ingestions = self.ingestion_history.len();

        PerformanceSummary {
            total_searches,
            total_ingestions,
            avg_search_time_ms: avg_search_time,
            fastest_search_ms: recent_searches.iter()
                .map(|m| m.search_time_ms)
                .fold(f64::INFINITY, f64::min),
            slowest_search_ms: recent_searches.iter()
                .map(|m| m.search_time_ms)
                .fold(0.0, f64::max),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct PerformanceSummary {
    pub total_searches: usize,
    pub total_ingestions: usize,
    pub avg_search_time_ms: f64,
    pub fastest_search_ms: f64,
    pub slowest_search_ms: f64,
}

/// Utility function to create animated progress indicator
pub fn create_progress_animation(step: usize) -> String {
    let frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
    frames[step % frames.len()].to_string()
}

/// Utility function to format duration for display
pub fn format_duration(duration: Duration) -> String {
    let ms = duration.as_secs_f64() * 1000.0;
    if ms < 1.0 {
        format!("{:.2}μs", ms * 1000.0)
    } else if ms < 1000.0 {
        format!("{:.2}ms", ms)
    } else {
        format!("{:.2}s", duration.as_secs_f64())
    }
}