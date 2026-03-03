package com.example.springairagdemo.config;

import io.milvus.client.MilvusServiceClient;
import io.milvus.grpc.GetCollectionStatisticsResponse;
import io.milvus.param.R;
import io.milvus.param.collection.FlushParam;
import io.milvus.param.collection.GetCollectionStatisticsParam;
import io.milvus.response.GetCollStatResponseWrapper;
import jakarta.annotation.PostConstruct;
import jakarta.annotation.Resource;
import org.apache.tika.Tika;
import org.apache.tika.exception.TikaException;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.advisor.vectorstore.QuestionAnswerAdvisor;
import org.springframework.ai.deepseek.DeepSeekChatModel;
import org.springframework.ai.document.Document;
import org.springframework.ai.rag.advisor.RetrievalAugmentationAdvisor;
import org.springframework.ai.rag.generation.augmentation.ContextualQueryAugmenter;
import org.springframework.ai.rag.retrieval.search.VectorStoreDocumentRetriever;
import org.springframework.ai.transformer.splitter.TokenTextSplitter;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.milvus.MilvusVectorStore;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.core.io.ClassPathResource;

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;

@Configuration
public class ConfigAI {

    //注入MilvusVectorStore
    @Resource
    private MilvusVectorStore vectorStore;

    //从配置文件中读取Milvus 集合名称
    @Value("${spring.ai.vectorstore.milvus.collection-name}")
    private String collectionName;

    //配置QuestionAnswerAdvisor,用于问答任务
    @Bean
    public QuestionAnswerAdvisor questionAnswerAdvisor() {
        return QuestionAnswerAdvisor.builder(vectorStore)
                .searchRequest(SearchRequest.builder().similarityThreshold(0.1d).topK(6).build()).build();
    }

    //配置RetrievalAugmentationAdvisor 用于增强检索服务器
    @Bean
    public RetrievalAugmentationAdvisor retrievalAugmentationAdvisor() {
        //VectorStoreDocumentRetriever 负责在向量数据库中根据查询获取最相关的文档
        // 支持根据相似度阈值、topK进行检索
        VectorStoreDocumentRetriever retriever = VectorStoreDocumentRetriever.builder()
                .vectorStore(vectorStore)
                .similarityThreshold(0.1d)
                .topK(6)
                .build();
        //ContextualQueryAugmenter 用于增强查询，
        //支持基于上下文的查询增强，例如根据用户输入的上下文信息生成更具体的查询，提高检索的准确性和效率
        ContextualQueryAugmenter cqa = ContextualQueryAugmenter.builder()
                .allowEmptyContext(true)
                .build();
        //返回RetrievalAugmentationAdvisor
        return RetrievalAugmentationAdvisor.builder().documentRetriever(retriever)
                .queryAugmenter(cqa)
                .build();
    }

    //配置 chatClient ，初始化聊天客户端
    @Bean
    public ChatClient chatClient(DeepSeekChatModel chatModel,QuestionAnswerAdvisor qaAdvisor) {
        return ChatClient.builder(chatModel)
                .defaultSystem("你是一个助手，回答用户问题是不要提及回复是从上下文信息中获取的，" + "不要回答你不知道的问题，如果你不知道答案，就回答：抱歉，我不清楚这个问题。").build();
    }

    @PostConstruct
    public void initVectorData() {
        System.out.println("初始化向量数据库...,写入到Milvus数据库中...");
        //初始化MilvusVectorStore
        MilvusServiceClient client =  (MilvusServiceClient) vectorStore.getNativeClient().get();

        //获取集合统计信息，查询集合的记录数量
        R<GetCollectionStatisticsResponse> resp = client.getCollectionStatistics(GetCollectionStatisticsParam.newBuilder().withCollectionName(collectionName).build());

        //获取实体数量，即数据行数
        long rowCount = new GetCollStatResponseWrapper(resp.getData()).getRowCount();

        System.out.println("Milvus vector_store 中数据数量：" + rowCount);

        //如果集合没有数据就写入
        if (rowCount == 0) {
            System.out.println("Milvus vector_store 中没有数据，开始写入...");
            loadAndStoreDocumentData();
        }

        //获取Milvus客户端并手动调用flush,刷新索引，确保数据被持久化到milvus数据库中
        System.out.println("Milvus vector_store 刷新索引...");
        client.flush(FlushParam.newBuilder().withCollectionNames(List.of(collectionName)).build());
    }

    /**
     * 读取word文件内容并存入 Milvus向量数据库
     */
    private void loadAndStoreDocumentData() {
        List<Document> documents = new ArrayList<>();
        try {
            var resource = new ClassPathResource("导游面试问答.doc");
            Tika tika = new Tika();
            String text = tika.parseToString(resource.getFile());

            //使用TokenTextSplitter将文本分割成多个小段，并创建Document对象
            TokenTextSplitter splitter = TokenTextSplitter.builder().withChunkSize(800).withMinChunkSizeChars(400).withKeepSeparator(true).build();

            //拆分文本
            List<Document> rowDocs = List.of(new Document(text));
            List<Document> chunks = splitter.apply(rowDocs);

            //遍历每个chunk，生成embedding 并存储
            for (Document chunk : chunks) {
                String chunText = chunk.getText().strip();
                System.out.println("正在写入：" + chunk);
                System.out.println("正在写入：" + chunText);
                if (!chunText.isBlank()){
                    documents.add(chunk);
                }
            }
        } catch (IOException e) {
            throw new RuntimeException(e);
        } catch (TikaException e) {
            throw new RuntimeException(e);
        }
        vectorStore.add(documents);
    }
}
