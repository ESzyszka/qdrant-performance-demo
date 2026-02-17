use chrono::{DateTime, Utc};
use rand::{thread_rng, Rng};
use rand::seq::SliceRandom;
use crate::hybrid_search::{Document, ProcessedDocument, generate_dense_embedding, generate_sparse_vector};

pub struct DataGenerator {
    categories: Vec<&'static str>,
    tags: Vec<&'static str>,
    authors: Vec<&'static str>,
    sample_content: Vec<&'static str>,
    sample_titles: Vec<&'static str>,
}

impl DataGenerator {
    pub fn new() -> Self {
        Self {
            categories: vec![
                "Technology", "Science", "Business", "Health", "Education", "Entertainment",
                "Sports", "Politics", "Travel", "Food", "Fashion", "Art", "Music",
                "Finance", "Environment", "Research", "Innovation", "Startup", "AI/ML",
                "Cybersecurity", "Software", "Hardware", "Mobile", "Web", "Cloud",
            ],
            tags: vec![
                "trending", "breaking", "analysis", "tutorial", "review", "guide",
                "tips", "howto", "deep-dive", "beginner", "advanced", "expert",
                "opinion", "research", "study", "case-study", "best-practices",
                "optimization", "performance", "scalability", "security", "privacy",
                "automation", "integration", "development", "deployment", "testing",
                "monitoring", "analytics", "data-science", "machine-learning",
                "artificial-intelligence", "neural-networks", "deep-learning",
                "computer-vision", "natural-language-processing", "robotics",
                "blockchain", "cryptocurrency", "fintech", "cloud-computing",
                "microservices", "containerization", "kubernetes", "docker",
                "serverless", "edge-computing", "5g", "iot", "smart-devices",
            ],
            authors: vec![
                "Alice Johnson", "Bob Smith", "Carol Davis", "David Wilson",
                "Emma Brown", "Frank Miller", "Grace Lee", "Henry Taylor",
                "Isabella Garcia", "Jack Anderson", "Katie Rodriguez", "Liam Martinez",
                "Mia Thompson", "Noah White", "Olivia Harris", "Parker Clark",
                "Quinn Lewis", "Rachel Walker", "Samuel Hall", "Tessa Allen",
                "Ursula Young", "Victor King", "Willow Wright", "Xavier Lopez",
                "Yara Hill", "Zachary Green", "Dr. Sarah Chen", "Prof. Michael Kim",
                "Dr. Jennifer Walsh", "Alex Kumar", "Maria Santos", "James Park",
            ],
            sample_content: vec![
                "Artificial intelligence and machine learning are transforming industries across the globe. From healthcare to finance, these technologies enable unprecedented automation and insights. Deep learning models can now process vast amounts of data to identify patterns invisible to human analysis.",

                "Cloud computing has revolutionized how businesses operate and scale. With services like AWS, Azure, and Google Cloud, organizations can deploy applications globally within minutes. Containerization with Docker and orchestration with Kubernetes have made deployments more reliable and scalable.",

                "Cybersecurity threats continue to evolve as digital transformation accelerates. Zero-trust architecture, multi-factor authentication, and AI-powered threat detection are becoming essential components of modern security strategies. Organizations must stay vigilant against sophisticated attacks.",

                "The rise of remote work has changed how teams collaborate and communicate. Digital collaboration tools, project management platforms, and video conferencing solutions have become critical infrastructure. Companies are reimagining workplace culture and productivity metrics.",

                "Sustainable technology solutions are gaining momentum as climate change concerns grow. Renewable energy systems, electric vehicles, and carbon capture technologies represent significant opportunities for innovation. Green computing practices are reducing energy consumption in data centers.",

                "Blockchain technology extends far beyond cryptocurrency applications. Smart contracts, supply chain transparency, and decentralized finance are creating new business models. However, scalability and energy consumption remain significant challenges to address.",

                "The Internet of Things connects billions of devices worldwide, generating massive amounts of data. Edge computing brings processing closer to data sources, reducing latency and bandwidth requirements. 5G networks enable new applications requiring real-time responsiveness.",

                "Data science and analytics drive evidence-based decision making across industries. Advanced visualization techniques, statistical modeling, and predictive analytics help organizations understand trends and optimize operations. Privacy regulations shape how data is collected and used.",

                "Software development practices continue to evolve with agile methodologies, DevOps culture, and continuous integration/deployment pipelines. Code quality, testing automation, and performance monitoring are essential for delivering reliable applications at scale.",

                "User experience design focuses on creating intuitive and accessible digital products. Human-centered design principles, usability testing, and inclusive design practices ensure technology serves diverse user needs. Mobile-first design approaches accommodate changing usage patterns.",

                "Financial technology innovations are democratizing access to banking, investing, and payment services. Digital wallets, peer-to-peer payments, and robo-advisors provide convenient alternatives to traditional financial institutions. Regulatory frameworks are adapting to new models.",

                "Healthcare technology advances improve patient outcomes and operational efficiency. Electronic health records, telemedicine platforms, and medical AI assist healthcare providers in diagnosis and treatment planning. Interoperability remains a key challenge in healthcare systems.",
            ],
            sample_titles: vec![
                "Advanced Machine Learning Techniques for Enterprise Applications",
                "Cloud Infrastructure Best Practices and Cost Optimization",
                "Cybersecurity Strategies for Remote Workforce Protection",
                "Building Scalable Microservices with Kubernetes",
                "Data Privacy Regulations and Compliance Framework",
                "Artificial Intelligence in Healthcare: Current Applications",
                "Blockchain Implementation in Supply Chain Management",
                "Performance Optimization for High-Traffic Web Applications",
                "DevOps Culture and Continuous Deployment Strategies",
                "Mobile App Development with Cross-Platform Frameworks",
                "Sustainable Computing and Green Technology Solutions",
                "Internet of Things Security and Device Management",
                "Financial Technology Trends and Market Disruption",
                "User Experience Design for Accessibility and Inclusion",
                "Quantum Computing: Current State and Future Potential",
                "Edge Computing Architecture for Real-Time Processing",
                "Natural Language Processing in Business Applications",
                "Computer Vision Applications in Manufacturing",
                "Robotic Process Automation Implementation Guide",
                "5G Network Deployment and Infrastructure Challenges",
                "Digital Transformation Strategies for Legacy Systems",
                "Open Source Software Governance and Security",
                "API Design Patterns for Modern Web Services",
                "Database Performance Tuning and Optimization",
                "Software Testing Automation and Quality Assurance",
            ],
        }
    }

    pub fn generate_documents(&self, count: usize) -> Vec<ProcessedDocument> {
        let mut rng = thread_rng();
        let mut documents = Vec::with_capacity(count);

        for i in 0..count {
            let category = self.categories.choose(&mut rng).unwrap();
            let author = self.authors.choose(&mut rng).unwrap();
            let title = self.sample_titles.choose(&mut rng).unwrap();
            let content = self.generate_content(&mut rng);

            // Generate 2-5 random tags
            let tag_count = rng.gen_range(2..=5);
            let mut selected_tags: Vec<String> = self.tags
                .choose_multiple(&mut rng, tag_count).cloned()
                .map(|s| s.to_string())
                .collect();

            // Add category-specific tags
            if category.contains("Technology") || category.contains("AI/ML") {
                selected_tags.push("tech".to_string());
            }
            if category.contains("Business") {
                selected_tags.push("business".to_string());
            }

            // Generate random date within the last 2 years
            let days_ago = rng.gen_range(0..730);
            let created_at = Utc::now() - chrono::Duration::days(days_ago as i64);

            let document = Document {
                id: format!("doc_{:08}", i),
                title: title.to_string(),
                content: content.clone(),
                category: category.to_string(),
                tags: selected_tags,
                created_at,
                author: author.to_string(),
                url: Some(format!("https://example.com/articles/doc_{}", i)),
            };

            // Generate embeddings
            let full_text = format!("{} {}", document.title, document.content);
            let dense_vector = generate_dense_embedding(&full_text);
            let sparse_vector = generate_sparse_vector(&full_text, 30000);

            documents.push(ProcessedDocument {
                document,
                dense_vector,
                sparse_vector,
            });

            if (i + 1) % 10000 == 0 {
                println!("Generated {} documents...", i + 1);
            }
        }

        println!("Generated {} total documents", count);
        documents
    }

    fn generate_content(&self, rng: &mut rand::rngs::ThreadRng) -> String {
        // Combine 2-4 sample content pieces to create longer, more realistic documents
        let num_pieces = rng.gen_range(2..=4);
        let selected_pieces: Vec<&str> = self.sample_content
            .choose_multiple(rng, num_pieces).cloned()
            .collect();

        // Add some variation with additional sentences
        let additional_sentences = vec![
            "This approach has shown significant improvements in efficiency and reliability.",
            "Early adoption by leading companies demonstrates the practical value of this technology.",
            "Industry experts predict continued growth and innovation in this area.",
            "Organizations should carefully evaluate their specific requirements and constraints.",
            "Implementation requires careful planning and stakeholder alignment.",
            "The technology stack includes modern frameworks and proven architectural patterns.",
            "Performance benchmarks indicate substantial improvements over traditional methods.",
            "Security considerations are paramount in any production deployment.",
            "Cost analysis shows favorable return on investment within 12-18 months.",
            "Future developments will likely address current limitations and expand capabilities.",
        ];

        let mut content = selected_pieces.join(" ");

        // Add 1-2 additional sentences
        let extra_count = rng.gen_range(1..=2);
        for _ in 0..extra_count {
            content.push(' ');
            content.push_str(additional_sentences.choose(rng).unwrap());
        }

        content
    }
}

impl Default for DataGenerator {
    fn default() -> Self {
        Self::new()
    }
}