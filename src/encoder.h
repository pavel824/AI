#ifndef ENCODER_H
#define ENCODER_H

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <unordered_map>
#include <cstdint>
#include <stdexcept>
#include <random>
#include "lib/Tokenizer/Modern-Text-Tokenizer.hpp"

// ==================== Класс для работы с эмбеддингами ====================
class Embeddings {
public:
    // Загружает бинарный файл эмбеддингов (формат: [vocab_size][dim][float])
    bool load(const std::string& filename) {
        std::ifstream in(filename, std::ios::binary);
        if (!in.is_open()) return false;

        int32_t header[2];
        in.read(reinterpret_cast<char*>(header), sizeof(header));
        vocab_size_ = header[0];
        dim_ = header[1];

        data_.resize(vocab_size_ * dim_);
        in.read(reinterpret_cast<char*>(data_.data()), data_.size() * sizeof(float));
        return !in.fail();
    }

    // Конвертирует текстовый .vec файл (формат FastText) в бинарный,
    // используя список токенов из vocab.txt для фильтрации и сопоставления.
    static bool convert_vec_to_bin(const std::string& vec_path,
                                   const std::string& vocab_path,
                                   const std::string& output_bin,
                                   float unk_scale = 0.1f) {
        // 1. Загружаем предобученные эмбеддинги из .vec в map
        std::ifstream vec_file(vec_path);
        if (!vec_file.is_open()) {
            std::cerr << "Cannot open .vec file: " << vec_path << std::endl;
            return false;
        }

        std::string line;
        std::getline(vec_file, line);
        std::istringstream header_stream(line);
        int pretrained_vocab, pretrained_dim;
        header_stream >> pretrained_vocab >> pretrained_dim;

        std::unordered_map<std::string, std::vector<float>> pretrained;
        int count = 0;
        while (std::getline(vec_file, line)) {
            std::istringstream iss(line);
            std::string word;
            iss >> word;
            std::vector<float> vec(pretrained_dim);
            for (int i = 0; i < pretrained_dim; ++i) {
                iss >> vec[i];
            }
            pretrained[word] = std::move(vec);
            if (++count % 100000 == 0)
                std::cout << "Loaded " << count << " words from .vec" << std::endl;
        }
        vec_file.close();

        // 2. Читаем ваш словарь токенов
        std::ifstream vocab_file(vocab_path);
        if (!vocab_file.is_open()) {
            std::cerr << "Cannot open vocab file: " << vocab_path << std::endl;
            return false;
        }
        std::vector<std::string> tokens;
        std::string token;
        while (std::getline(vocab_file, token)) {
            if (!token.empty()) tokens.push_back(token);
        }
        vocab_file.close();

        int vocab_size = tokens.size();
        std::cout << "Your vocabulary size: " << vocab_size << std::endl;

        // 3. Генератор для неизвестных токенов
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dist(-unk_scale, unk_scale);

        // 4. Формируем матрицу эмбеддингов
        std::vector<std::vector<float>> embeddings(vocab_size, std::vector<float>(pretrained_dim));
        int found = 0;
        for (int i = 0; i < vocab_size; ++i) {
            const std::string& word = tokens[i];
            auto it = pretrained.find(word);
            if (it != pretrained.end()) {
                embeddings[i] = it->second;
                ++found;
            } else {
                for (int d = 0; d < pretrained_dim; ++d) {
                    embeddings[i][d] = dist(gen);
                }
            }
        }
        std::cout << "Found " << found << " / " << vocab_size << " tokens in pretrained embeddings." << std::endl;

        // 5. Сохраняем в бинарный файл
        std::ofstream bin_out(output_bin, std::ios::binary);
        if (!bin_out.is_open()) {
            std::cerr << "Cannot create output binary file: " << output_bin << std::endl;
            return false;
        }
        int32_t header[2] = {vocab_size, pretrained_dim};
        bin_out.write(reinterpret_cast<char*>(header), sizeof(header));
        for (const auto& vec : embeddings) {
            bin_out.write(reinterpret_cast<const char*>(vec.data()), vec.size() * sizeof(float));
        }
        bin_out.close();

        std::cout << "Binary embeddings saved to: " << output_bin << std::endl;
        return true;
    }

    const float* operator[](int id) const {
        if (id < 0 || id >= vocab_size_)
            throw std::out_of_range("Embeddings: id out of range");
        return &data_[id * dim_];
    }

    int vocab_size() const { return vocab_size_; }
    int dim() const { return dim_; }

private:
    int vocab_size_ = 0;
    int dim_ = 0;
    std::vector<float> data_;
};

// ==================== Основной класс Encoder ====================
class Encoder {
public:
    Encoder() {
        tokenizer_.set_lowercase(true)
                  .set_split_on_punctuation(true)
                  .set_keep_punctuation(true);
    }

    bool load_vocab(const std::string& vocab_path) {
        return tokenizer_.load_vocab(vocab_path);
    }

    bool load_embeddings(const std::string& embeddings_path) {
        return embeddings_.load(embeddings_path);
    }

    std::vector<int> encode(const std::string& text) const {
        return tokenizer_.encode(text);
    }

    std::string decode(const std::vector<int>& ids) const {
        return tokenizer_.decode(ids);
    }

    const float* get_embedding(int token_id) const {
        if (embeddings_.vocab_size() == 0)
            throw std::runtime_error("Embeddings not loaded!");
        return embeddings_[token_id];
    }

    int embedding_dim() const {
        return embeddings_.dim();
    }

    bool has_embeddings() const {
        return embeddings_.vocab_size() > 0;
    }

    // Размер словаря (предполагается, что токенизатор предоставляет vocab_size)
    int vocab_size() const {
        return tokenizer_.vocab_size();  // если метода нет, придётся хранить отдельно
    }

private:
    mutable MecanikDev::TextTokenizer tokenizer_;
    Embeddings embeddings_;
};

#endif // ENCODER_H
