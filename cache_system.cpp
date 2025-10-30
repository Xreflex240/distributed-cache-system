#include <iostream>
#include <unordered_map>
#include <list>
#include <mutex>
#include <shared_mutex>
#include <chrono>
#include <optional>
#include <functional>
#include <thread>
#include <vector>
#include <memory>
#include <map>       
#include <set>        
// Thread-safe LRU Cache with TTL (Time-To-Live) support
template<typename K, typename V>
class LRUCache {
private:
    struct CacheNode {
        K key;
        V value;
        std::chrono::steady_clock::time_point expiry;
        
        CacheNode(K k, V v, std::chrono::steady_clock::time_point exp) 
            : key(k), value(v), expiry(exp) {}
    };
    
    size_t capacity_;
    std::list<CacheNode> cache_list_;
    std::unordered_map<K, typename std::list<CacheNode>::iterator> cache_map_;
    mutable std::shared_mutex mutex_;
    
    // Statistics
    size_t hits_ = 0;
    size_t misses_ = 0;
    
    bool isExpired(const std::chrono::steady_clock::time_point& expiry) const {
        return std::chrono::steady_clock::now() > expiry;
    }
    
public:
    explicit LRUCache(size_t capacity) : capacity_(capacity) {
        if (capacity == 0) {
            throw std::invalid_argument("Cache capacity must be positive");
        }
    }
    
    // Put with TTL (in seconds)
    void put(const K& key, const V& value, int ttl_seconds = 3600) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        
        auto expiry = std::chrono::steady_clock::now() + 
                      std::chrono::seconds(ttl_seconds);
        
        auto it = cache_map_.find(key);
        
        // Key exists - update and move to front
        if (it != cache_map_.end()) {
            cache_list_.erase(it->second);
            cache_map_.erase(it);
        }
        
        // Add new entry to front
        cache_list_.emplace_front(key, value, expiry);
        cache_map_[key] = cache_list_.begin();
        
        // Evict if over capacity
        if (cache_map_.size() > capacity_) {
            auto last = cache_list_.back();
            cache_map_.erase(last.key);
            cache_list_.pop_back();
        }
    }
    
    // Get value
    std::optional<V> get(const K& key) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        
        auto it = cache_map_.find(key);
        
        if (it == cache_map_.end()) {
            misses_++;
            return std::nullopt;
        }
        
        // Check if expired
        if (isExpired(it->second->expiry)) {
            cache_list_.erase(it->second);
            cache_map_.erase(it);
            misses_++;
            return std::nullopt;
        }
        
        // Move to front (most recently used)
        cache_list_.splice(cache_list_.begin(), cache_list_, it->second);
        hits_++;
        return it->second->value;
    }
    
    // Remove key
    bool remove(const K& key) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        
        auto it = cache_map_.find(key);
        if (it == cache_map_.end()) {
            return false;
        }
        
        cache_list_.erase(it->second);
        cache_map_.erase(it);
        return true;
    }
    
    // Get cache statistics
    void getStats(size_t& hits, size_t& misses, double& hit_rate) const {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        hits = hits_;
        misses = misses_;
        size_t total = hits_ + misses_;
        hit_rate = total > 0 ? static_cast<double>(hits_) / total * 100.0 : 0.0;
    }
    
    // Clear all entries
    void clear() {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        cache_list_.clear();
        cache_map_.clear();
    }
    
    // Get current size
    size_t size() const {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        return cache_map_.size();
    }
    
    // Clean expired entries
    size_t cleanExpired() {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        size_t removed = 0;
        
        auto it = cache_list_.begin();
        while (it != cache_list_.end()) {
            if (isExpired(it->expiry)) {
                cache_map_.erase(it->key);
                it = cache_list_.erase(it);
                removed++;
            } else {
                ++it;
            }
        }
        
        return removed;
    }
};

// Consistent Hashing for distributed cache
class ConsistentHash {
private:
    std::map<size_t, std::string> ring_;
    size_t num_replicas_;
    std::hash<std::string> hasher_;
    mutable std::shared_mutex mutex_;
    
public:
    explicit ConsistentHash(size_t replicas = 150) : num_replicas_(replicas) {}
    
    void addNode(const std::string& node) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        
        for (size_t i = 0; i < num_replicas_; ++i) {
            std::string virtual_node = node + "#" + std::to_string(i);
            size_t hash = hasher_(virtual_node);
            ring_[hash] = node;
        }
    }
    
    void removeNode(const std::string& node) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        
        for (size_t i = 0; i < num_replicas_; ++i) {
            std::string virtual_node = node + "#" + std::to_string(i);
            size_t hash = hasher_(virtual_node);
            ring_.erase(hash);
        }
    }
    
    std::optional<std::string> getNode(const std::string& key) const {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        
        if (ring_.empty()) {
            return std::nullopt;
        }
        
        size_t hash = hasher_(key);
        auto it = ring_.lower_bound(hash);
        
        if (it == ring_.end()) {
            it = ring_.begin();
        }
        
        return it->second;
    }
    
    size_t getNodeCount() const {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        std::set<std::string> unique_nodes;
        for (const auto& [hash, node] : ring_) {
            unique_nodes.insert(node);
        }
        return unique_nodes.size();
    }
};

// Distributed Cache System
template<typename K, typename V>
class DistributedCache {
private:
    std::unordered_map<std::string, std::unique_ptr<LRUCache<K, V>>> nodes_;
    ConsistentHash hash_ring_;
    mutable std::shared_mutex mutex_;
    
public:
    DistributedCache() = default;
    
    void addNode(const std::string& node_id, size_t capacity) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        nodes_[node_id] = std::make_unique<LRUCache<K, V>>(capacity);
        hash_ring_.addNode(node_id);
        std::cout << "Added node: " << node_id << std::endl;
    }
    
    void removeNode(const std::string& node_id) {
        std::unique_lock<std::shared_mutex> lock(mutex_);
        hash_ring_.removeNode(node_id);
        nodes_.erase(node_id);
        std::cout << "Removed node: " << node_id << std::endl;
    }
    
    void put(const K& key, const V& value, int ttl_seconds = 3600) {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        
        auto node_id = hash_ring_.getNode(std::to_string(key));
        if (!node_id) {
            throw std::runtime_error("No nodes available in the cluster");
        }
        
        auto it = nodes_.find(*node_id);
        if (it != nodes_.end()) {
            it->second->put(key, value, ttl_seconds);
        }
    }
    
    std::optional<V> get(const K& key) {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        
        auto node_id = hash_ring_.getNode(std::to_string(key));
        if (!node_id) {
            return std::nullopt;
        }
        
        auto it = nodes_.find(*node_id);
        if (it != nodes_.end()) {
            return it->second->get(key);
        }
        
        return std::nullopt;
    }
    
    void printStats() const {
        std::shared_lock<std::shared_mutex> lock(mutex_);
        
        std::cout << "\n=== Distributed Cache Statistics ===" << std::endl;
        std::cout << "Active nodes: " << nodes_.size() << std::endl;
        
        for (const auto& [node_id, cache] : nodes_) {
            size_t hits, misses;
            double hit_rate;
            cache->getStats(hits, misses, hit_rate);
            
            std::cout << "\nNode: " << node_id << std::endl;
            std::cout << "  Size: " << cache->size() << std::endl;
            std::cout << "  Hits: " << hits << std::endl;
            std::cout << "  Misses: " << misses << std::endl;
            std::cout << "  Hit Rate: " << hit_rate << "%" << std::endl;
        }
    }
};

// Demo and testing
int main() {
    std::cout << "=== Distributed Cache System Demo ===" << std::endl;
    
    // Create distributed cache with 3 nodes
    DistributedCache<int, std::string> cache;
    cache.addNode("node1", 5);
    cache.addNode("node2", 5);
    cache.addNode("node3", 5);
    
    std::cout << "\n--- Testing basic operations ---" << std::endl;
    
    // Insert data
    cache.put(1, "user_data_1", 60);
    cache.put(2, "user_data_2", 60);
    cache.put(3, "user_data_3", 60);
    cache.put(4, "user_data_4", 60);
    cache.put(5, "user_data_5", 60);
    
    std::cout << "Inserted 5 key-value pairs" << std::endl;
    
    // Retrieve data
    for (int i = 1; i <= 5; ++i) {
        auto result = cache.get(i);
        if (result) {
            std::cout << "Key " << i << ": " << *result << std::endl;
        }
    }
    
    // Test cache miss
    auto miss = cache.get(999);
    std::cout << "Key 999 (should miss): " << (miss ? *miss : "NOT FOUND") << std::endl;
    
    std::cout << "\n--- Testing concurrent access ---" << std::endl;
    
    // Simulate concurrent operations
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&cache, t]() {
            for (int i = 0; i < 25; ++i) {
                int key = t * 100 + i;
                cache.put(key, "thread_" + std::to_string(t) + "_data_" + std::to_string(i), 120);
                cache.get(key);
            }
        });
    }
    
    for (auto& thread : threads) {
        thread.join();
    }
    
    std::cout << "Completed 100 concurrent operations across 4 threads" << std::endl;
    
    // Print statistics
    cache.printStats();
    
    std::cout << "\n--- Testing node removal (simulating failure) ---" << std::endl;
    cache.removeNode("node2");
    
    // Insert more data after node removal
    cache.put(1000, "after_removal", 60);
    auto result = cache.get(1000);
    std::cout << "Data after node removal: " << (result ? *result : "NOT FOUND") << std::endl;
    
    cache.printStats();
    
    std::cout << "\n=== Demo Complete ===" << std::endl;
    
    return 0;
}