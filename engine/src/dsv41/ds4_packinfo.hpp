// Strata. The pack report (ds4_packinfo.cpp): `strata-dsv41 --pack-info --pack <dir>`.  Host only: no device, no weights.
#pragma once

#include <cstdio>
#include <string>
#include <vector>

#include "../one/core/one_loader.hpp"   // LD3: OneTensorDir

namespace strata::ds4 {

/// Prints the pack's type map, its bytes an expert / a token, its tier sizes and the tensors whose type has no device
/// kernel.  0 when the pack's description was read, non-zero (and a line saying what is missing) otherwise.
int pack_info(const std::string& dir, std::FILE* out);

/// LD3: the pack index (<dir>/tensors.txt) as one tensor directory of the loader layer (core/one_loader.hpp).  Reads no weight.
/// file_names = the file names as written in tensors.txt (empty text = none); the directory file index is the same index.
/// false + why: the file is missing, a file name repeats, or a tensor name is in the index twice.
bool pack_directory(const std::string& dir, one::loader::OneTensorDir& out, std::vector<std::string>& file_names, std::string& why);

/// The format id (core/one_reader.hpp) of a dtype name of tensors.txt: BF16 / F32 / F16 keep theirs, every block type is GGUF_RAW.
int pack_row_fmt(const std::string& dtype);

}  // namespace strata::ds4
