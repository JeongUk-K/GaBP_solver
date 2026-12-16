#include <my_gbp_cpp/graph.hpp>
#include <my_gbp_cpp/detail/parallel_for.hpp>

#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace my_gbp {
namespace {

Matrix solve_system(const Matrix& matrix, const Matrix& rhs) {
    Eigen::PartialPivLU<Matrix> decomposition(matrix);
    if ((decomposition.matrixLU().diagonal().array() == 0.0).any()) {
        throw std::runtime_error("Singular information matrix");
    }
    Matrix solution = decomposition.solve(rhs);
    if (!solution.allFinite()) {
        throw std::runtime_error("Non-finite solution of the information system");
    }
    return solution;
}

void check_update_weight(double weight) {
    if (!(weight > 0.0 && weight <= 1.0)) {
        throw std::invalid_argument("update_weight must be in (0, 1]");
    }
}

void check_eta_damping(double damping) {
    if (!(damping >= 0.0 && damping < 1.0)) {
        throw std::invalid_argument("eta_damping must be in [0, 1)");
    }
}

Matrix symmetrize(const Matrix& matrix) {
    return 0.5 * (matrix + matrix.transpose());
}

}  // namespace

FactorGraph::FactorGraph(Options options) : options(options) {
    check_eta_damping(this->options.eta_damping);
}

const Variable& FactorGraph::add_variable(Manifold manifold, Matrix mean, Matrix covariance,
                                         std::optional<Matrix> initial_covariance) {
    if (!manifold.accepts(mean)) {
        throw std::invalid_argument("Variable mean must be a valid state of the manifold");
    }
    return variables_.emplace_back(first_variable_id_ + variables_.size(), manifold,
                                   std::move(mean), std::move(covariance), std::move(initial_covariance));
}

const Factor& FactorGraph::add_factor(std::vector<const Variable*> variables, Matrix covariance,
                                     Factor::Residual residual, Factor::Jacobian jacobian,
                                     std::optional<double> huber_threshold) {
    return add_factor_impl(std::move(variables), std::move(covariance), std::move(residual),
                           std::move(jacobian), false, huber_threshold);
}

const Factor& FactorGraph::add_native_factor(std::vector<const Variable*> variables, Matrix covariance,
                                            Factor::Residual residual, Factor::Jacobian jacobian,
                                            std::optional<double> huber_threshold) {
    return add_factor_impl(std::move(variables), std::move(covariance), std::move(residual),
                           std::move(jacobian), true, huber_threshold);
}

const Factor& FactorGraph::add_factor_impl(std::vector<const Variable*> variables, Matrix covariance,
                                          Factor::Residual residual, Factor::Jacobian jacobian,
                                          bool parallel_relinearization, std::optional<double> huber_threshold) {
    if (variables.empty()) {
        throw std::invalid_argument("A factor requires at least one variable");
    }
    for (std::size_t i = 0; i < variables.size(); ++i) {
        const auto* variable = variables[i];
        if (!variable || variable->id - first_variable_id_ >= variables_.size()
            || &this->variable(variable->id) != variable) {
            throw std::invalid_argument("Factor variables must belong to the graph");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (variables[j] == variable) {
                throw std::invalid_argument("A factor cannot connect to the same variable twice");
            }
        }
    }
    std::vector<Variable*> endpoints;
    endpoints.reserve(variables.size());
    for (const auto* variable : variables) {
        endpoints.push_back(&variables_[variable->id - first_variable_id_]);
    }
    return attach_factor(endpoints, std::move(covariance), std::move(residual), std::move(jacobian),
                         parallel_relinearization, huber_threshold);
}

const Factor& FactorGraph::attach_factor(const std::vector<Variable*>& variables, Matrix covariance,
                                        Factor::Residual residual, Factor::Jacobian jacobian,
                                        bool parallel_relinearization, std::optional<double> huber_threshold) {
    // Reserve before adding the factor so a failed registration leaves adjacency unchanged.
    for (auto* variable : variables) {
        auto& edges = variable->edges;
        edges.reserve(edges.size() + 1);
    }
    auto factor = std::make_unique<Factor>(next_factor_id_,
                                         std::vector<const Variable*>(variables.begin(), variables.end()),
                                         std::move(covariance), std::move(residual), std::move(jacobian),
                                         parallel_relinearization, huber_threshold);
    factors_.push_back(std::move(factor));
    ++next_factor_id_;
    const auto& added = *factors_.back();
    for (std::size_t i = 0; i < added.variables.size(); ++i) {
        variables[i]->edges.emplace_back(&added, i);
    }
    return added;
}

std::vector<std::size_t> FactorGraph::prune_before(std::size_t first_variable_id) {
    std::vector<std::size_t> removed_factors;
    if (first_variable_id <= first_variable_id_) {
        return removed_factors;
    }

    for (const auto& variable : variables_) {
        if (variable.id >= first_variable_id) {
            break;
        }
        if (variable.external_edge_count != 0) {
            throw std::invalid_argument("Remove cross-robot factors before pruning their variables");
        }
    }

    removed_factors.reserve(factors_.size());
    const auto expired = [first_variable_id](const Variable* variable) { return variable->id < first_variable_id; };
    const auto kept_end = std::remove_if(factors_.begin(), factors_.end(), [&](const auto& factor) {
        if (std::none_of(factor->variables.begin(), factor->variables.end(), expired)) {
            return false;
        }
        removed_factors.push_back(factor->id);
        for (const auto* variable : factor->variables) {
            if (!expired(variable)) {
                auto& edges = variables_[variable->id - first_variable_id_].edges;
                edges.erase(std::remove_if(edges.begin(), edges.end(), [&](const auto& edge) {
                    return edge.first == factor.get();
                }), edges.end());
            }
        }
        return true;
    });
    factors_.erase(kept_end, factors_.end());
    while (!variables_.empty() && expired(&variables_.front())) {
        variables_.pop_front();
        ++first_variable_id_;
    }
    return removed_factors;
}

const Factor& FactorGraph::factor(std::size_t id) const {
    const auto match = std::lower_bound(factors_.begin(), factors_.end(), id,
                                        [](const auto& factor, std::size_t key) { return factor->id < key; });
    if (match == factors_.end() || (*match)->id != id) {
        throw std::out_of_range("Unknown factor ID");
    }
    return **match;
}

std::vector<std::size_t> FactorGraph::factor_ids() const {
    std::vector<std::size_t> ids;
    ids.reserve(factors_.size());
    for (const auto& factor : factors_) {
        ids.push_back(factor->id);
    }
    return ids;
}

void FactorGraph::compute_all_factors() {
    for (auto& factor : factors_) {
        factor->linearize(factor->states());
    }
}

void FactorGraph::relinearise_factors() {
    if (!options.nonlinear_factors) {
        return;
    }
    const auto relinearize = [&](Factor& factor) {
        auto states = factor.states();
        double squared_change = 0.0;
        for (std::size_t i = 0; i < states.size(); ++i) {
            squared_change += factor.variables[i]->manifold.local(factor.references[i], states[i]).squaredNorm();
        }
        if (std::sqrt(squared_change) > options.beta && factor.iters_since_relin >= options.min_linear_iters) {
            factor.linearize(std::move(states));
            factor.iters_since_relin = 0;
            factor.eta_damping = 0.0;
        } else {
            ++factor.iters_since_relin;
        }
    };

    // Only native factors may run on workers. Keep callback factors in registration order.
    auto first = factors_.begin();
    while (first != factors_.end()) {
        if (!(*first)->parallel_relinearization) {
            relinearize(**first);
            ++first;
            continue;
        }
        const auto last = std::find_if(first + 1, factors_.end(), [](const auto& entry) {
            return !entry->parallel_relinearization;
        });
        detail::parallel_for(static_cast<std::size_t>(last - first), [&](std::size_t index) {
            relinearize(*first[index]);
        });
        first = last;
    }
}

Gaussian FactorGraph::cavity(const Variable& variable, const Matrix& reference, const Factor* excluded) {
    auto result = variable.prior.rebase(variable.manifold, reference);
    for (const auto& [factor, slot] : variable.edges) {
        if (factor == excluded) {
            continue;
        }
        const auto incoming = factor->messages[slot].rebase(variable.manifold, reference);
        result.eta += incoming.eta;
        result.lam += incoming.lam;
    }
    return result;
}

std::vector<Gaussian> FactorGraph::outgoing(const Factor& factor, double damping) const {
    std::vector<Gaussian> messages;
    messages.reserve(factor.variables.size());
    Matrix joint_lam = factor.information.lam;
    Vector joint_eta = factor.information.eta;
    const auto& offsets = factor.offsets;

    for (std::size_t i = 0; i < factor.variables.size(); ++i) {
        const auto& variable = *factor.variables[i];
        const auto incoming = !factor.initial_cavities.empty() && factor.initial_cavities[i]
            ? factor.initial_cavities[i]->rebase(variable.manifold, factor.references[i])
            : cavity(variable, factor.references[i], &factor);
        joint_lam.block(offsets[i], offsets[i], variable.manifold.dofs, variable.manifold.dofs) += incoming.lam;
        joint_eta.segment(offsets[i], variable.manifold.dofs) += incoming.eta;
    }

    for (std::size_t i = 0; i < factor.variables.size(); ++i) {
        const auto& variable = *factor.variables[i];
        messages.emplace_back(variable.manifold, factor.references[i]);
        auto& message = messages.back();
        const auto begin = offsets[i];
        const auto end = offsets[i + 1];
        const auto dim = end - begin;
        // Use the factor alone for the recipient's block, and eliminate all other variables.
        message.lam = factor.information.lam.block(begin, begin, dim, dim);
        message.eta = factor.information.eta.segment(begin, dim);
        if (offsets.back() > dim) {
            std::vector<Eigen::Index> remaining;
            remaining.reserve(offsets.back() - dim);
            for (Eigen::Index j = 0; j < begin; ++j) {
                remaining.push_back(j);
            }
            for (Eigen::Index j = end; j < offsets.back(); ++j) {
                remaining.push_back(j);
            }

            const Matrix cross = joint_lam(Eigen::seqN(begin, dim), remaining);
            const auto other_dim = offsets.back() - dim;
            Matrix rhs(other_dim, dim + 1);
            rhs.leftCols(dim) = cross.transpose();
            rhs.col(dim) = joint_eta(remaining);
            const Matrix eliminated = solve_system(joint_lam(remaining, remaining), rhs);
            message.lam.noalias() -= cross * eliminated.leftCols(dim);
            message.lam = symmetrize(message.lam);
            message.eta.noalias() -= cross * eliminated.col(dim);
        }
        if (damping != 0.0) {
            const auto old = factor.messages[i].rebase(variable.manifold, factor.references[i]);
            message.eta = (1.0 - damping) * message.eta + damping * old.eta;
            message.lam = symmetrize((1.0 - damping) * message.lam + damping * old.lam);
        }
    }
    return messages;
}

void FactorGraph::compute_all_messages(bool local_relin) {
    check_eta_damping(options.eta_damping);
    std::vector<std::vector<Gaussian>> next(factors_.size());
    std::vector<double> damping(factors_.size(), options.eta_damping);
    if (options.nonlinear_factors && local_relin) {
        for (std::size_t i = 0; i < factors_.size(); ++i) {
            const auto& factor = *factors_[i];
            damping[i] = factor.iters_since_relin >= options.num_undamped_iters
                ? options.eta_damping : 0.0;
        }
    }

    // Every factor reads the previous sweep's messages until this phase finishes.
    detail::parallel_for(factors_.size(), [&](std::size_t i) {
        next[i] = outgoing(*factors_[i], damping[i]);
    });
    for (std::size_t i = 0; i < factors_.size(); ++i) {
        factors_[i]->messages = std::move(next[i]);
        factors_[i]->initial_cavities.clear();
        factors_[i]->eta_damping = damping[i];
    }
}

void FactorGraph::update_belief(Variable& variable, double update_weight) {
    const auto& manifold = variable.manifold;
    const auto belief = cavity(variable, variable.mean, nullptr);
    const Vector delta = solve_system(belief.lam, belief.eta);
    Matrix mean = manifold.retract(belief.reference, update_weight * delta);
    auto rebased = belief.rebase(manifold, mean);
    Matrix cov = symmetrize(solve_system(rebased.lam, Matrix::Identity(manifold.dofs, manifold.dofs)));
    variable.mean = std::move(mean);
    variable.belief = std::move(rebased);
    variable.cov = std::move(cov);
}

void FactorGraph::update_all_beliefs(double update_weight) {
    check_update_weight(update_weight);
    detail::parallel_for(variables_.size(), [&](std::size_t i) {
        update_belief(variables_[i], update_weight);
    });
}

void FactorGraph::synchronous_iteration(bool local_relin, double update_weight) {
    check_update_weight(update_weight);
    check_eta_damping(options.eta_damping);
    if (local_relin) {
        relinearise_factors();
    }
    compute_all_messages(local_relin);
    update_all_beliefs(update_weight);
}

double FactorGraph::energy() const {
    double value = 0.0;
    for (const auto& factor : factors_) {
        value += factor->energy();
    }
    for (const auto& variable : variables_) {
        const auto& prior = variable.prior;
        const Vector delta = variable.manifold.local(prior.reference, variable.mean);
        value += 0.5 * delta.dot(prior.lam * delta) - prior.eta.dot(delta);
    }
    return value;
}

States FactorGraph::get_states() const {
    States states;
    states.reserve(variables_.size());
    for (const auto& variable : variables_) {
        states.push_back(variable.mean);
    }
    return states;
}

double FactorGraph::mean_change(const States& previous) const {
    if (previous.size() != variables_.size()) {
        throw std::invalid_argument("Expected one previous mean per variable");
    }
    double change = 0.0;
    for (const auto& variable : variables_) {
        const auto& reference = previous[variable.id - first_variable_id_];
        if (reference.rows() != variable.mean.rows() || reference.cols() != variable.mean.cols()) {
            throw std::invalid_argument("Previous mean shape must match the current variable");
        }
        change += variable.manifold.local(reference, variable.mean).squaredNorm();
    }
    return std::sqrt(change);
}

std::size_t FactorGraph::edge_count() const {
    std::size_t count = 0;
    for (const auto& factor : factors_) {
        count += factor->variables.size();
    }
    return count;
}

}  // namespace my_gbp
