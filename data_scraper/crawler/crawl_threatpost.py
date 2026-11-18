from selenium import webdriver
from selenium.common import WebDriverException
from selenium.webdriver.common.by import By
import time
from typing import List


class ThreatpostCrawler:
    def __init__(self, headless: bool = True):
        self.headless = headless
        self.driver = None

    def start_webdriver_session(self):
        options = webdriver.ChromeOptions()
        if self.headless:
            options.add_argument("--headless")
        self.driver = webdriver.Chrome(options=options)
        return self.driver

    def crawl_threatpost_by_url(self, urls: List[str]) -> List[dict]:
        if not self.driver:
            self.start_webdriver_session()

        results = []
        success, fail, session_count = 0, 0, 0

        for cur_url in urls:
            if session_count > 400:
                session_count = 0
                self.driver.quit()
                self.start_webdriver_session()

            try:
                self.driver.get(cur_url)
                self.driver.implicitly_wait(5)
                print(f"Processing: {self.driver.current_url}")

                try:
                    title = ""
                    try:
                        title_element = self.driver.find_element(By.TAG_NAME, "h1")
                        title = title_element.text.strip()
                    except:
                        try:
                            title_element = self.driver.find_element(By.CLASS_NAME, "c-article__title")
                            title = title_element.text.strip()
                        except:
                            title = "No title found"

                    content = ""
                    search_results_paragraphs = self.driver.find_element(
                        By.CLASS_NAME, "c-article__main"
                    ).find_elements(By.TAG_NAME, "p")

                    self.driver.implicitly_wait(5)
                    for para in search_results_paragraphs:
                        content += para.text + " "

                    article = {
                        "url": cur_url,
                        "title": title,
                        "content": content.strip(),
                        "source": "threatpost"
                    }

                    results.append(article)
                    success += 1
                    time.sleep(0.5)

                except Exception as e:
                    print(f'[ERROR] article error: {e}')
                    fail += 1
                    continue

                session_count += 1

            except WebDriverException as e:
                print(f'[ERROR] WebDriverException: {e}')
                continue
            except Exception as e:
                print(f'[ERROR] ({cur_url}): {e}')
                continue

        if self.driver:
            self.driver.quit()

        print(f'Total stats: SUCCESS {success}, FAIL {fail}')
        return results
