# Qdrant Hybrid Search Performance Demo 🚀

This project demonstrates **real-time performance visualization** for Qdrant's hybrid search capabilities, perfect for live demos to showcase the power of vector databases at scale.

## Features ✨

### 🎬 **Real-Time Performance Visualization**
- Live search timing displays (sub-millisecond precision)
- Interactive throughput meters during document ingestion
- Animated progress bars and performance categorization
- Hybrid scoring breakdown visualization (semantic + BM25)

### 🔍 **Hybrid Search Capabilities**
- **Dense Vector Search**: 384-dimensional semantic embeddings
- **Sparse Vector Simulation**: BM25-style keyword matching
- **Advanced Filtering**: Multi-tag, category, date range queries
- **Concurrent Search**: Multiple queries executed in parallel

### 📊 **Performance Analytics**
- Real-time search latency tracking
- Document ingestion throughput monitoring
- Performance trend analysis
- Concurrent query stress testing

## Demo Modes 🎯

### 1. **Interactive Live Demo**
```bash
cargo run live
```
**Perfect for live presentations!** Features:
- Animated document ingestion with real-time throughput
- Progressive search complexity (8 different query types)
- Screen-clearing updates for dramatic effect
- Concurrent search stress test finale

### 2. **Performance Benchmark**
```bash
cargo run benchmark
```
**For technical deep-dives:**
- Quick setup with 10,000 documents
- 50 automated search benchmark
- Statistical analysis and performance metrics
- Average/min/max latency reporting

### 3. **Standard Demo**
```bash
cargo run
```
**Comprehensive feature showcase:**
- Detailed hybrid search examples
- Multiple filtering scenarios
- Performance summaries and architecture explanations

## Live Demo Highlights 🎪

### Phase 1: **Live Data Ingestion** 💾
- **Progressive Loading**: 500 → 1K → 2K → 5K documents
- **Real-time Metrics**: Throughput visualization with animated bars
- **Batch Processing**: Live progress with screen updates every 10 batches

### Phase 2: **Interactive Search Performance** 🔍
- **8 Diverse Queries**: AI, Blockchain, Cloud, Data Science, Security, Web Dev, Mobile, DevOps
- **Real-time Visualization**: Search time categorization (Lightning/Fast/Good/Slow)
- **Hybrid Scoring**: Live breakdown of semantic vs BM25 contributions
- **Results Preview**: Top 3 matches with scores

### Phase 3: **Concurrent Stress Test** 🔄
- **Parallel Execution**: All 8 queries simultaneously
- **Concurrency Metrics**: Total time vs individual query performance
- **Efficiency Analysis**: Throughput under load visualization

## Performance Categories 🏆

The demo categorizes performance in real-time:
- 🚀 **LIGHTNING** (< 10ms): Sub-10ms searches
- ⚡ **FAST** (10-50ms): Production-ready performance
- 👍 **GOOD** (50-100ms): Acceptable for most use cases
- ⏳ **SLOW** (> 100ms): Needs optimization

## Technical Architecture 🏗️

### Collection Configuration
- **Vector Dimensions**: 384 (MiniLM-compatible)
- **Distance Metric**: Cosine similarity
- **Shards**: 4 (horizontal scaling)
- **Segments**: 16 optimized for 2M points each
- **Memory Mapping**: Enabled for large datasets

### Hybrid Scoring Formula
```
Final Score = 0.7 × Semantic Score + 0.3 × BM25 Score
```

## Prerequisites 📋

1. **Qdrant Server**: Running on `localhost:6334`
   ```bash
   docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant
   ```

2. **Rust**: Latest stable version
   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   ```

## Live Demo Tips 🎭

### For Maximum Impact:
1. **Start with Ingestion**: `cargo run live` shows dramatic throughput visualization
2. **Highlight Speed**: Point out sub-10ms search times in real-time
3. **Explain Hybrid**: Show how semantic + keyword matching work together
4. **Stress Test**: Demonstrate concurrent query capabilities
5. **Scale Discussion**: Mention production recommendations (1M+ docs)

### Talking Points:
- "Sub-millisecond search latencies even during live ingestion"
- "Hybrid scoring combines the best of semantic and keyword search"
- "Horizontal scaling with multiple shards for production workloads"
- "Real-time performance monitoring and optimization"

## Production Scaling 🚀

The demo includes production recommendations:
- **1M+ Documents**: Increase to 8-16 shards
- **Memory Optimization**: Enable quantization (Scalar/Product)
- **Cold Storage**: On-disk storage for infrequently accessed data
- **Real Embeddings**: Replace mock vectors with actual transformer models
- **Distributed Deployment**: Multi-node clusters with replica sets

## Customization 🎨

### Adding New Queries:
Edit `demo_queries` in `src/live_demo.rs`:
```rust
let demo_queries = vec![
    ("Your Category", "your search query here"),
    // ... more queries
];
```

### Adjusting Performance Thresholds:
Modify categories in `src/performance_visualizer.rs`:
```rust
let performance_category = match metrics.search_time_ms {
    t if t < 5.0 => ("🚀 BLAZING", "green"),  // Adjust thresholds
    // ... other categories
};
```

### Document Generation:
Customize sample data in `src/main.rs` `generate_documents()` function.

## Architecture Files 📁

- `src/main.rs` - Standard demo with comprehensive examples
- `src/live_demo.rs` - Interactive live demo and benchmark modes
- `src/performance_visualizer.rs` - Real-time metrics and visualization
- `src/hybrid_search.rs` - Full hybrid search implementation
- `src/simple_hybrid.rs` - Simplified hybrid search demo

---

**Perfect for:** Technical demos, conference presentations, customer showcases, and performance benchmarking of vector databases at scale.

**Demo Duration:**
- Live Demo: ~5-7 minutes
- Benchmark: ~2-3 minutes
- Standard Demo: ~3-5 minutes