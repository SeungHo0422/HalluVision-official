from typing import List, Dict, Any, Optional
from tqdm import tqdm
import traceback

from .base_client import BaseLLMClient, get_client_for_model
from config.settings import Settings


class QuestionAnsweringHandler:

    def __init__(self,
                 model: str = Settings.DEFAULT_MODEL,
                 api_key: Optional[str] = None,
                 client: Optional[BaseLLMClient] = None):
        self.model = model
        self.client = client if client is not None else get_client_for_model(model, api_key=api_key)
        self.labels = Settings.QA_LABELS

    def create_qa_prompt(self, source_text: str) -> str:
        prompt = f"""
        # Main Role
        - You're a famous NER Expert in CTI (Cyber Threat Intelligence) domain. Your task is to generate several questions that ask meaningful information about the content of a malware article retrieved from a popular malware blog post.

        # Main Instructions
        - Answer questions from blog text data given as input. The questions are also specified below. Answer each question in a section enclosed by three backticks.
        - Please note that these blogs are all related to CTI.
        - All answers to the questions must be short answers. It would be great if you could answer the question with just one entity.
        - If you determine that there is no appropriate answer to a question, you MUST print 'no answer'.
        - You only need to provide data on the answers to five questions, separated by commas.

        ## Input blog text data
        {source_text}

        # Questions
        Question 1 : What is the main MALWARE covered in this article?
        Answer 1 : ```Your Answer for Question 1```
        Question 2 : What is the main SYSTEM covered in this article?
        Answer 2 : ```Your Answer for Question 2```
        Question 3 : What is the main VULNERABILITY covered in this article?
        Answer 3 : ```Your Answer for Question 3```
        Question 4 : What is the main INDICATOR covered in this article?
        Answer 4 : ```Your Answer for Question 4```
        Question 5 : What is the main ORGANIZATION covered in this article?
        Answer 5 : ```Your Answer for Question 5```

        # You Expected Responses
        - Remove triple backticks when you response
        {{Answer1, Answer2, Answer3, Answer4, Answer5}}
        """
        return prompt

    def qa_article(self, source_text: str) -> str:
        try:
            prompt = self.create_qa_prompt(source_text)
            response = self.client.simple_prompt(
                prompt,
                temperature=Settings.QA_TEMPERATURE
            )
            return response

        except Exception as e:
            print(f"[ERROR] QA failed: {e}")
            traceback.print_exc()
            raise

    def parse_qa_response(self, qa_response: str) -> Dict[str, str]:
        try:
            clean_response = qa_response.strip("{} ")
            answers = [answer.strip() for answer in clean_response.split(',')]

            if len(answers) == len(self.labels):
                return dict(zip(self.labels, answers))
            else:
                print(f"Warning: Expected {len(self.labels)} answers, got {len(answers)}")
                while len(answers) < len(self.labels):
                    answers.append("no answer")
                return dict(zip(self.labels, answers[:len(self.labels)]))

        except Exception as e:
            print(f"Error parsing QA response: {e}")
            return {label: "no answer" for label in self.labels}

    def qa_scraped_data(
        self,
        scraped_data: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        results = []

        for data in tqdm(scraped_data, desc="Processing scraped data QA"):
            try:
                content = data.get("combined_content", "")

                if not content.strip():
                    print(f"No content found for {data.get('malware_name', 'unknown')}")
                    continue

                qa_response = self.qa_article(content)
                parsed_qa = self.parse_qa_response(qa_response)

                result = {
                    "malware_name": data.get("malware_name"),
                    "original_content": content,
                    "qa_text": qa_response,
                    "parsed_qa": parsed_qa,
                    "model": self.model,
                    "sources_used": data.get("metadata", {}).get("sources_used", [])
                }

                results.append(result)

            except Exception as e:
                print(f"Error processing QA for {data.get('malware_name', 'unknown')}: {e}")
                continue

        return results


def qa_article(source_text: str, model: str = Settings.DEFAULT_MODEL) -> str:
    qa_handler = QuestionAnsweringHandler(model)
    return qa_handler.qa_article(source_text)


if __name__ == "__main__":
    if Settings.validate_api_key():
        qa_handler = QuestionAnsweringHandler()

        test_text = """
        Zeus is a Trojan horse malware package that runs on versions of Microsoft Windows.
        It targets banking information and uses man-in-the-browser attacks.
        The malware affects Windows systems and is associated with the Zeus criminal organization.
        It exploits browser vulnerabilities and uses network indicators for communication.
        """

        qa_response = qa_handler.qa_article(test_text)
        parsed_qa = qa_handler.parse_qa_response(qa_response)

        print(f"QA Response: {qa_response}")
        print(f"Parsed QA: {parsed_qa}")
    else:
        print("OpenAI API key not found. Please set OPENAI_API_KEY environment variable.")
