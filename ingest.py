import yaml
from rag_pipeline import RAGPipeline


def main():
    with open('./config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    rag = RAGPipeline(config)
    rag.ingest(config['paths']['data_dir'])
    print("🎉 知识库构建完成！")


if __name__ == "__main__":
    main()