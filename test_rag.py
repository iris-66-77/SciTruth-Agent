"""
Test script for RAG Agent
"""
import sys
sys.path.insert(0, 'f:/SciTruth Agent')

from app.rag.rag_agent import RAGAgent
import asyncio

async def test_rag_agent():
    print("=== Testing RAG Agent ===")
    
    # Create RAG agent
    agent = RAGAgent()
    print("✓ RAG Agent created")
    
    # Upload test document
    doc_content = """实验一：维生素C对感冒的影响

假设：维生素C可以缩短感冒持续时间。

方法：随机双盲对照试验，500名参与者，每天服用1000mg维生素C或安慰剂，持续3个月。

结果：维生素C组感冒持续时间平均缩短1.5天，p值<0.05。

结论：维生素C对缩短感冒病程有显著效果。
"""
    doc1 = agent.upload_document("experiment1.txt", doc_content.encode('utf-8'), {"author": "Zhang et al.", "year": "2023"})
    print(f"✓ Uploaded document 1: {doc1['file_name']}")
    
    # Upload second document
    doc_content2 = """实验二：维生素C剂量研究

假设：高剂量维生素C(2000mg/天)比标准剂量(1000mg/天)更有效。

方法：三臂随机对照试验，900名参与者分为三组：安慰剂组、1000mg组、2000mg组。

结果：2000mg组感冒发生率降低20%，1000mg组降低15%，安慰剂组无明显变化。

结论：高剂量维生素C效果优于标准剂量，但差异不显著。
"""
    doc2 = agent.upload_document("experiment2.txt", doc_content2.encode('utf-8'), {"author": "Wang et al.", "year": "2022"})
    print(f"✓ Uploaded document 2: {doc2['file_name']}")
    
    # List documents
    docs = agent.list_documents()
    print(f"\n✓ Listed {len(docs)} documents:")
    for doc in docs:
        print(f"  - {doc['metadata'].get('file_name')} (ID: {doc['id'][:8]}...)")
    
    # Test retrieval
    results = agent.retrieve_context("维生素C 感冒", top_k=3)
    print(f"\n✓ Retrieval results for '维生素C 感冒':")
    for i, result in enumerate(results, 1):
        print(f"  {i}. Similarity: {result['similarity']:.2f}")
        print(f"     Chunk: {result['chunk'][:50]}...")
    
    # Test answer without LLM
    answer = await agent.answer("维生素C对感冒有什么效果？", use_llm=False)
    print(f"\n✓ Answer without LLM:")
    print(f"  Query: {answer['query']}")
    print(f"  Answer: {answer['answer'][:100]}...")
    print(f"  Confidence: {answer['confidence']}%")
    
    # Test summarize
    summary = await agent.summarize_documents()
    print(f"\n✓ Document summary:")
    print(f"  Documents: {summary['document_count']}")
    print(f"  Summary: {summary['summary'][:150]}...")
    
    # Test hypothesis analysis
    analysis = await agent.analyze_hypothesis()
    print(f"\n✓ Hypothesis analysis:")
    print(f"  Documents: {analysis['document_count']}")
    print(f"  Analysis: {analysis['analysis'][:150]}...")
    
    print("\n=== All tests completed ===")

if __name__ == "__main__":
    asyncio.run(test_rag_agent())