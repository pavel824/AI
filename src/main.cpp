#include <torch/torch.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstdlib>
#include <random>
#include "encoder.h"

// ==================== Загрузка бинарных эмбеддингов в тензор ====================
torch::Tensor load_embeddings_tensor(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) throw std::runtime_error("Cannot open embeddings file");

    int32_t vocab_size, dim;
    file.read(reinterpret_cast<char*>(&vocab_size), sizeof(int32_t));
    file.read(reinterpret_cast<char*>(&dim), sizeof(int32_t));

    std::vector<float> data(vocab_size * dim);
    file.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(float));

    return torch::from_blob(data.data(), {vocab_size, dim}, torch::kFloat32).clone();
}

// ==================== Загрузка текстового корпуса в ID ====================
std::vector<int64_t> load_text_ids(const std::string& text_file, Encoder& enc) {
    std::ifstream file(text_file);
    if (!file.is_open()) throw std::runtime_error("Cannot open text file: " + text_file);
    std::string line, text;
    while (std::getline(file, line)) text += line + " ";
    auto ids = enc.encode(text);
    return std::vector<int64_t>(ids.begin(), ids.end());
}

// ==================== Датасет для языковой модели ====================
class TextDataset : public torch::data::Dataset<TextDataset> {
public:
    TextDataset(const std::vector<int64_t>& data, int64_t seq_len)
        : data_(data), seq_len_(seq_len) {
        num_samples_ = (data_.size() - 1) / seq_len_;
    }

    torch::data::Example<> get(size_t index) override {
        size_t start = index * seq_len_;
        std::vector<int64_t> input_ids(seq_len_), target_ids(seq_len_);
        for (size_t i = 0; i < seq_len_; ++i) {
            input_ids[i] = data_[start + i];
            target_ids[i] = data_[start + i + 1];
        }
        return {
            torch::tensor(input_ids, torch::kInt64),
            torch::tensor(target_ids, torch::kInt64)
        };
    }

    torch::optional<size_t> size() const override { return num_samples_; }

private:
    std::vector<int64_t> data_;
    int64_t seq_len_;
    size_t num_samples_;
};

// ==================== Трансформер (decoder-only) ====================
class TransformerLMImpl : public torch::nn::Module {
public:
    TransformerLMImpl(int vocab_size, int d_model, int nhead, int num_layers, int max_seq_len)
    : embedding_(torch::nn::EmbeddingOptions(vocab_size, d_model)),
      pos_embedding_(torch::nn::EmbeddingOptions(max_seq_len, d_model)),
      decoder_layer_(torch::nn::TransformerDecoderLayerOptions(d_model, nhead)),  // убрали .batch_first(false)
      decoder_(decoder_layer_, num_layers),  // batch_first = false (по умолчанию)
      linear_(d_model, vocab_size) {
    register_module("embedding", embedding_);
    register_module("pos_embedding", pos_embedding_);
    register_module("decoder_layer", decoder_layer_);
    register_module("decoder", decoder_);
    register_module("linear", linear_);
    }

    void load_pretrained_embeddings(const torch::Tensor& pretrained) {
        torch::NoGradGuard no_grad;
        embedding_->weight.copy_(pretrained);
        embedding_->weight.set_requires_grad(false); // заморозка предобученных эмбеддингов
    }

    torch::Tensor forward(torch::Tensor input) {
        int64_t batch_size = input.size(0);
        int64_t seq_len = input.size(1);
        auto device = input.device();

        // Эмбеддинги токенов + позиционные
        auto token_emb = embedding_(input);                                 // (batch, seq_len, d_model)
        auto positions = torch::arange(seq_len, torch::kLong).to(device)
                            .unsqueeze(0).expand({batch_size, seq_len});   // (batch, seq_len)
        auto pos_emb = pos_embedding_(positions);                           // (batch, seq_len, d_model)
        auto emb = token_emb + pos_emb;                                     // (batch, seq_len, d_model)

        // Трансформер ожидает (seq_len, batch, d_model)
        emb = emb.transpose(0, 1);                                          // (seq_len, batch, d_model)

        // Причинная маска (верхний треугольник)
        auto mask = torch::full({seq_len, seq_len}, -1e9, torch::kFloat32).to(device);
        mask = torch::triu(mask, 1);                                        // (seq_len, seq_len)

        // Декодер (self-attention)
        auto output = decoder_(emb, emb, /*tgt_mask=*/mask);                // (seq_len, batch, d_model)
        output = output.transpose(0, 1);                                    // (batch, seq_len, d_model)
        output = linear_(output);                                           // (batch, seq_len, vocab_size)
        return output;
    }

private:
    torch::nn::Embedding embedding_;
    torch::nn::Embedding pos_embedding_;
    torch::nn::TransformerDecoderLayer decoder_layer_;
    torch::nn::TransformerDecoder decoder_;
    torch::nn::Linear linear_;
};

TORCH_MODULE(TransformerLM);   // создаёт holder-класс TransformerLM

// ==================== Основная функция ====================
int main() {
    try {
        // 1. Инициализация энкодера (ваш класс)
        Encoder enc;
        if (!enc.load_vocab("data/vocab.txt") || !enc.load_embeddings("data/embeddings.bin")) {
            std::cerr << "Failed to load vocab/embeddings" << std::endl;
            return 1;
        }

        int vocab_size = enc.vocab_size();
        int embedding_dim = enc.embedding_dim();
        std::cout << "Vocabulary size: " << vocab_size << std::endl;
        std::cout << "Embedding dimension: " << embedding_dim << std::endl;

        // 2. Загружаем предобученные эмбеддинги как тензор
        torch::Tensor pretrained_emb = load_embeddings_tensor("data/embeddings.bin");
        std::cout << "Pretrained embeddings shape: " << pretrained_emb.sizes() << std::endl;

        // 3. Параметры трансформера
        int d_model = embedding_dim;      // размер модели (должен совпадать с размерностью эмбеддингов)
        int nhead = 6;                     // количество голов (d_model % nhead == 0)
        int num_layers = 8;                // количество слоёв декодера
        int max_seq_len = 512;              // максимальная длина для позиционных эмбеддингов

        TransformerLM model(vocab_size, d_model, nhead, num_layers, max_seq_len);
        model->load_pretrained_embeddings(pretrained_emb);
        std::cout << "Transformer model created." << std::endl;

        // 4. Подготовка данных (файл train_data.txt должен лежать в data/)
        auto ids = load_text_ids("data/train_data.txt", enc);
        std::cout << "Loaded " << ids.size() << " tokens from train_data.txt" << std::endl;

        int seq_len = 64;   // длина обучающих последовательностей (можно менять)
        auto dataset = TextDataset(ids, seq_len);
        auto transformed_dataset = dataset.map(torch::data::transforms::Stack<>());
        auto dataloader = torch::data::make_data_loader<torch::data::samplers::RandomSampler>(
            std::move(transformed_dataset),
            torch::data::DataLoaderOptions().batch_size(64).workers(2));

        // 5. Оптимизатор (эмбеддинги заморожены, остальное обучается)
        torch::optim::Adam optimizer(model->parameters(), torch::optim::AdamOptions(1e-3));

        // 6. Цикл обучения
        int epochs = 20;
        model->train();
        for (int epoch = 0; epoch < epochs; ++epoch) {
            float epoch_loss = 0.0;
            int batches = 0;
            for (auto& batch : *dataloader) {
                torch::Tensor inputs = batch.data;   // (batch, seq_len)
                torch::Tensor targets = batch.target; // (batch, seq_len)

                optimizer.zero_grad();
                auto logits = model->forward(inputs); // (batch, seq_len, vocab_size)

                auto loss = torch::nn::functional::cross_entropy(
                    logits.view({-1, vocab_size}),
                    targets.view(-1)
                );

                loss.backward();
                optimizer.step();

                epoch_loss += loss.item().toFloat();
                batches++;
            }
            std::cout << "Epoch " << epoch+1 << " average loss: " << epoch_loss / batches << std::endl;
        }

        // 7. Сохранение модели
        torch::save(model, "transformer_model.pt");
        std::cout << "Model saved to transformer_model.pt" << std::endl;

        // 8. Генерация текста
        model->eval();
        std::string prompt = "Hello everybody";
        std::vector<int> prompt_ids = enc.encode(prompt);
        if (prompt_ids.empty()) prompt_ids = {0};

        torch::Tensor input = torch::tensor(prompt_ids).unsqueeze(0).to(torch::kInt64); // (1, len)

        int max_gen_len = 50;
        std::cout << "Generated text: " << prompt;
        for (int i = 0; i < max_gen_len; ++i) {
            auto logits = model->forward(input);                       // (1, current_len, vocab_size)
            auto last_logits = logits[0][-1];                           // (vocab_size)
            auto probs = torch::softmax(last_logits, -1);
            auto next_token = torch::multinomial(probs, 1).item<int64_t>();

            input = torch::cat({input, torch::tensor({{next_token}}).to(torch::kInt64)}, 1);

            std::string token_str = enc.decode({(int)next_token});
            std::cout << token_str;

            if (next_token == enc.encode(".")[0]) break;
        }
        std::cout << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}