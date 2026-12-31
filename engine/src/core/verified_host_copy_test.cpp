#include "strata/core/verified_host_copy.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
using namespace strata::core;
int main() {
    int checks=0;
    auto check=[&](bool b) { ++checks; if(!b) std::abort(); };
    std::array<uint8_t, 128> cpu{}, other{};
    // Distinct host and GPU virtual address; only translation is legal.
    auto* d = reinterpret_cast<uint8_t*>(uintptr_t(0x100000));
    check(verified_host_alias(cpu.data(),d,cpu.size(),reinterpret_cast<uint8_t*>(uintptr_t(0x100000)+32),64)==cpu.data()+32);
    check(verified_host_alias(cpu.data(),d,cpu.size(),reinterpret_cast<uint8_t*>(uintptr_t(0x100000)+127),1)==cpu.data()+127);
    check(!verified_host_alias(cpu.data(),d,cpu.size(),reinterpret_cast<uint8_t*>(uintptr_t(0x100000)+127),2));
    check(!verified_host_alias(cpu.data(),d,cpu.size(),reinterpret_cast<uint8_t*>(uintptr_t(0x100000)+128),1));
    check(!verified_host_alias(cpu.data(),d,cpu.size(),reinterpret_cast<uint8_t*>(uintptr_t(0x100000)-1),1));
    check(!verified_host_alias(nullptr,d,cpu.size(),d,1));
    check(!verified_host_alias(cpu.data(),nullptr,cpu.size(),d,1));
    check(!verified_host_alias(cpu.data(),d,cpu.size(),nullptr,1));
    check(!verified_host_alias(cpu.data(),d,0,d,1));
    check(!verified_host_alias(cpu.data(),d,SIZE_MAX,d,1));
    using A=std::array<uint8_t*,4>;
    const std::array<size_t,4> n{32,32,0,0};
    const A s{cpu.data(),cpu.data()+32,nullptr,nullptr};
    check(nonoverlapping_host_copies(s,A{other.data(),other.data()+32,nullptr,nullptr},n));
    check(nonoverlapping_host_copies(s,s,n)); // exact in-place only
    check(nonoverlapping_host_copies(s,A{cpu.data(),other.data(),nullptr,nullptr},n));
    check(!nonoverlapping_host_copies(s,A{cpu.data()+1,other.data(),nullptr,nullptr},n));
    check(!nonoverlapping_host_copies(s,A{other.data(),other.data()+1,nullptr,nullptr},n));
    check(!nonoverlapping_host_copies(s,A{cpu.data()+32,other.data(),nullptr,nullptr},n));
    check(!nonoverlapping_host_copies(s,A{other.data(),cpu.data(),nullptr,nullptr},n));
    check(!nonoverlapping_host_copies(s,A{nullptr,other.data(),nullptr,nullptr},n));
    std::printf("verified_host_copy_test: %d checks\n",checks);
}
