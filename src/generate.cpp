#include <torch/torch.h>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include "encoder.h"

// ==================== Загрузка эмбеддингов (если нужны для проверки) ====================
// (Но при загрузке модели веса уже есть, эмбеддинги не обязательны, если не планируется их менять)

// ==================== Та же архитектура модели ====================
class TransformerLMImpl : public torch::nn::Module {
public:
    TransformerLMImpl(int vocab_size, int d_model, int nhead, int num_layers, int max_seq_len)
        : embedding_(torch::nn::EmbeddingOptions(vocab_size, d_model)),
          pos_embedding_(torch::nn::EmbeddingOptions(max_seq_len, d_model)),
          decoder_layer_(torch::nn::TransformerDecoderLayerOptions(d_model, nhead)),
          decoder_(decoder_layer_, num_layers),
          linear_(d_model, vocab_size) {
        register_module("embedding", embedding_);
        register_module("pos_embedding", pos_embedding_);
        register_module("decoder_layer", decoder_layer_);
        register_module("decoder", decoder_);
        register_module("linear", linear_);
    }

    torch::Tensor forward(torch::Tensor input) {
        int64_t batch_size = input.size(0);
        int64_t seq_len = input.size(1);
        auto device = input.device();

        auto token_emb = embedding_(input);
        auto positions = torch::arange(seq_len, torch::kLong).to(device)
                            .unsqueeze(0).expand({batch_size, seq_len});
        auto pos_emb = pos_embedding_(positions);
        auto emb = token_emb + pos_emb;

        emb = emb.transpose(0, 1); // (seq_len, batch, d_model)

        // Причинная маска
        auto mask = torch::full({seq_len, seq_len}, -1e9, torch::kFloat32).to(device);
        mask = torch::triu(mask, 1);

        auto output = decoder_(emb, emb, mask); // (seq_len, batch, d_model)
        output = output.transpose(0, 1);        // (batch, seq_len, d_model)
        output = linear_(output);                // (batch, seq_len, vocab_size)
        return output;
    }

private:
    torch::nn::Embedding embedding_;
    torch::nn::Embedding pos_embedding_;
    torch::nn::TransformerDecoderLayer decoder_layer_;
    torch::nn::TransformerDecoder decoder_;
    torch::nn::Linear linear_;
};

TORCH_MODULE(TransformerLM);  // создаёт holder-класс

// ==================== Генерация ====================
std::string generate(TransformerLM& model, Encoder& enc, const std::string& prompt, int max_gen_len = 50, float temperature = 1.0) {
    model->eval();
    torch::NoGradGuard no_grad;

    // Кодируем промпт
    std::vector<int> prompt_ids = enc.encode(prompt);
    if (prompt_ids.empty()) prompt_ids = {0};  // токен unknown или начало

    torch::Tensor input = torch::tensor(prompt_ids).unsqueeze(0).to(torch::kInt64); // (1, len)

    std::string generated = prompt;
    for (int i = 0; i < max_gen_len; ++i) {
        // Подаём всю текущую последовательность
        auto logits = model->forward(input);                // (1, current_len, vocab_size)
        auto last_logits = logits[0][-1] / temperature;     // (vocab_size)

        auto probs = torch::softmax(last_logits, -1);
        auto next_token = torch::multinomial(probs, 1).item<int64_t>();

        // Декодируем токен (может быть частью слова)
        std::string token_str = enc.decode({(int)next_token});
        generated += token_str;

        // Добавляем токен к входу
        input = torch::cat({input, torch::tensor({{next_token}}).to(torch::kInt64)}, 1);

        // Опционально: останавливаемся на точке или спецсимволе конца
        if (next_token == enc.encode(".")[0]) break;
    }
    return generated;
}

int main(int argc, char* argv[]) {
    try {
        // 1. Загружаем энкодер
        Encoder enc;
        if (!enc.load_vocab("data/vocab.txt") || !enc.load_embeddings("data/embeddings.bin")) {
            std::cerr << "Failed to load vocab/embeddings" << std::endl;
            return 1;
        }

        int vocab_size = enc.vocab_size();
        int embedding_dim = enc.embedding_dim();
        std::cout << "Vocabulary size: " << vocab_size << std::endl;
        std::cout << "Embedding dimension: " << embedding_dim << std::endl;

        // 2. Создаём модель с теми же параметрами, что и при обучении
        int d_model = embedding_dim;
        int nhead = 6;            // должно совпадать с обучением
        int num_layers = 4;        // должно совпадать с обучением
        int max_seq_len = 512;     // должно совпадать с обучением

        TransformerLM model(vocab_size, d_model, nhead, num_layers, max_seq_len);

        // 3. Загружаем веса
        torch::load(model, "transformer_model.pt");
        std::cout << "Model loaded from transformer_model.pt" << std::endl;

        // 4. Получаем промпт (из аргументов командной строки или по умолчанию)
        std::string prompt = "Call me Ishmael.";
        if (argc > 1) {
            prompt = argv[1];
            // Если аргументов несколько, объединяем
            for (int i = 2; i < argc; ++i) {
                prompt += " " + std::string(argv[i]);
            }
        }

        std::cout << "Prompt: " << prompt << std::endl;

        // 5. Генерируем текст
        std::string generated = generate(model, enc, prompt, 100, 0.8); // температура 0.8 для менее хаотичного вывода
        std::cout << "Generated text:\n" << generated << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}