import json
from typing import List, Dict, Any
from pathlib import Path

from data_scraper.crawler import ThreatpostCrawler


class DataScraper:
    def __init__(self, output_dir: str = "scraped_data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.threatpost_crawler = ThreatpostCrawler()

    def scrape(self, threatpost_urls_file: str, max_articles: int = 4940) -> List[Dict[str, Any]]:
        with open(threatpost_urls_file, 'r', encoding='utf-8') as f:
            urls = [line.strip() for line in f if line.strip()]
        print(f"Found {len(urls)} Threatpost URLs in {threatpost_urls_file}")

        selected_urls = urls[:max_articles]
        print(f"[INFO] Crawling first {len(selected_urls)} URLs for articles...")
        articles = self.threatpost_crawler.crawl_threatpost_by_url(selected_urls)

        results = []
        for i, article in enumerate(articles):
            title = article.get('title', 'No title')
            content = article.get('content', '')
            results.append({
                "malware_name": f"threatpost_article_{i+1}",
                "article_title": title,
                "article_url": article.get('url', ''),
                "combined_content": f"Title: {title}\n\n{content}",
                "sources": {
                    "threatpost": {
                        "url": article.get('url', ''),
                        "title": title,
                        "content_length": len(content)
                    }
                },
                "metadata": {
                    "total_paragraphs": 1,
                    "article_index": i+1,
                    "source": "threatpost"
                }
            })

        print(f"Threatpost: {len(results)} articles processed")
        return results

    def save_results(self, results: List[Dict[str, Any]], filepath: str):
        output_path = Path(filepath)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Results saved to: {output_path}")
