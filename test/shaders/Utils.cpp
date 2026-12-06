// SPDX-License-Identifier: Apache-2.0

#include "Utils.hpp"
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef KOMPUTE_OPT_WEBGPU
extern "C" {
int kp_glsl_to_spirv(const char* glsl_src,
                     uint32_t** out_words,
                     size_t* out_word_count,
                     char* err_buf,
                     size_t err_buf_len);
void kp_spirv_free(uint32_t* words, size_t word_count);
}
#endif

std::vector<uint32_t>
compileSource(const std::string& source)
{
#ifdef KOMPUTE_OPT_WEBGPU
    uint32_t* rawWords = nullptr;
    size_t wordCount = 0;
    char errBuf[1024] = {};
    if (!kp_glsl_to_spirv(
          source.c_str(), &rawWords, &wordCount, errBuf, sizeof(errBuf))) {
        throw std::runtime_error(
          std::string("Error running GLSL->SPIR-V compiler: ") + errBuf);
    }
    std::vector<uint32_t> spirv(rawWords, rawWords + wordCount);
    kp_spirv_free(rawWords, wordCount);
    return spirv;
#else
    std::ofstream fileOut("tmp_kp_shader.comp");
    fileOut << source;
    fileOut.close();
    if (system(
          std::string(
            "glslangValidator -V tmp_kp_shader.comp -o tmp_kp_shader.comp.spv")
            .c_str())) {
        throw std::runtime_error("Error running glslangValidator command");
    }
    std::ifstream fileStream("tmp_kp_shader.comp.spv", std::ios::binary);
    std::vector<char> buffer;
    buffer.insert(
      buffer.begin(), std::istreambuf_iterator<char>(fileStream), {});
    return { reinterpret_cast<uint32_t*>(buffer.data()),
             reinterpret_cast<uint32_t*>(buffer.data() + buffer.size()) };
#endif
}
