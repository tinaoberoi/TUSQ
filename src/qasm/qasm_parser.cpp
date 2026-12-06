#include "qasm/qasm_parser.hpp"
#include <vector>
#include <string_view>
#include <iostream>
#include <exception>

QASMParser::QASMParser(char const* const filename) : input_file(filename, std::ios::in), openqasm_version(0) {
    if (!input_file.is_open()) {
        throw std::runtime_error("Failed to open QASM file.");
    }
    std::string line;
    while (!input_file.eof()) {
        std::getline(input_file, line);
        // Remove the indentation, so that an indented gate is not read as an empty command
        line.erase(0, line.find_first_not_of(" \t"));
        // Empty line or single-char line (stray whitespace/newline), ignore
        if (line.size() <= 1) {
            continue;
        }
        // If the line is a comment, ignore the line.
        if (line[0] == '/' && line[1] == '/') {
            continue;
        }
        std::string_view line_ref (line);
        std::vector<std::string_view> tokens = tokenize_line(line_ref);
        parse_tokens(tokens, line_ref);
    }
}

std::vector<std::string_view> QASMParser::tokenize_line(std::string_view& line_ref, char sep) {
    std::vector<std::string_view> tokens;
    std::size_t start = 0;
    std::size_t end = 0;
    std::string_view token;
    while (end < line_ref.size()) {
        // Check if we have a comment. If we do, then stop parsing any further
        if (line_ref[start] == '/' && (start + 1 < line_ref.size()) && line_ref[start + 1] == '/') {
            break;
        }
        end = line_ref.find(sep, start);
        token = line_ref.substr(start, end - start);
        tokens.push_back(token);
        start = end + 1;
    }
    return tokens;
}

// Parse comma-separated parameters from a gate command like "rz(1.23)" or "u3(pi/4,-pi/2,0)".
// Handles: numeric literals, pi, -pi, pi/2, -pi/2, pi/N, -pi/N.
static std::vector<double> parse_params(std::string_view const command) {
    std::vector<double> params {};
    std::size_t paren_start = command.find("(");
    std::size_t paren_end   = command.find(")");
    if (paren_start == std::string_view::npos ||
        paren_end   == std::string_view::npos ||
        paren_end   == paren_start + 1) {
        return params;
    }

    // Work entirely within the substring between the parentheses
    std::string_view param_string = command.substr(paren_start + 1, paren_end - paren_start - 1);

    std::size_t pos = 0;
    while (pos <= param_string.size()) {
        std::size_t comma = param_string.find(',', pos);
        std::string_view param_arg;
        if (comma == std::string_view::npos) {
            param_arg = param_string.substr(pos);
            pos = param_string.size() + 1; // signal loop exit
        } else {
            param_arg = param_string.substr(pos, comma - pos);
            pos = comma + 1;
        }

        double value;
        if (param_arg == "pi") {
            value = M_PI;
        } else if (param_arg == "pi/2") {
            value = M_PI_2;
        } else if (param_arg == "-pi") {
            value = -M_PI;
        } else if (param_arg == "-pi/2") {
            value = -M_PI_2;
        } else if (param_arg.size() > 3 && param_arg.substr(0, 3) == "pi/") {
            value = M_PI / std::stod(std::string(param_arg.substr(3)));
        } else if (param_arg.size() > 4 && param_arg.substr(0, 4) == "-pi/") {
            value = -M_PI / std::stod(std::string(param_arg.substr(4)));
        } else {
            value = std::stod(std::string(param_arg));
        }
        params.push_back(value);
    }
    return params;
}

static int parse_qubit_index(std::string_view token) {
    return std::stoi(std::string(token.substr(token.find('[') + 1)));
}

void QASMParser::parse_tokens(std::vector<std::string_view> const& tokens, std::string_view const& line_ref) {
    // Empty line encountered
    if (tokens.size() == 0) {
        return;
    }
    std::string_view const command = tokens[0];

    // The gate name is the command without its parameters, for example "rz" for "rz(1.23)".
    // We compare full names, so that an unknown gate such as "rzx" does not match "rz".
    std::string_view const gate_name = command.substr(0, command.find('('));

    // We also maintain the remainder of the string in case we require it for comma separation
    std::string_view rem = line_ref.substr(command.size());

    if (command == "OPENQASM") {
        // OPENQASM Version
        openqasm_version = tokens[1][0] - '0';
    } else if (command == "include" || command == "barrier") {
        // Directives we can safely ignore for simulation purposes
    } else if (command == "qreg") {
        // Quantum Registers
        std::string name(tokens[1].substr(0, tokens[1].find('[')));
        int size = std::stoi(std::string(tokens[1].substr(tokens[1].find('[') + 1)));
        qregs[name] = size;
    } else if (command == "creg") {
        // Classical Registers
        std::string name (tokens[1].substr(0, tokens[1].find('[')));
        int size = std::stoi(std::string(tokens[1].substr(tokens[1].find('[') + 1)));
        cregs[name] = size;
    } else if (command == "h" || command == "x" || command == "sx" ||
               command == "y" || command == "z") {
        std::string_view reg_name = tokens[1].substr(0, tokens[1].find('['));
        int target_qubit_index = parse_qubit_index(tokens[1]);

        GateName gn;
        if      (command == "h")  { gn = GateName::H;  }
        else if (command == "x")  { gn = GateName::X;  }
        else if (command == "sx") { gn = GateName::Sx; }
        else if (command == "y")  { gn = GateName::Y;  }
        else                      { gn = GateName::Z;  }

        gate_applications.push_back(
            std::make_tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>(
                std::move(gn), std::string(reg_name), {target_qubit_index}, {}, {})
        );
    } else if (command == "cx") {
        // CX Gate
        std::string_view reg_name = tokens[1].substr(0, tokens[1].find('['));

        std::vector<std::string_view> token_args = tokenize_line(rem, ',');
        std::size_t start, end;
        start = token_args[0].find('[');
        end   = token_args[0].find(']');
        int control_qubit_index = std::stoi(std::string(token_args[0].substr(start+1, end - start - 1)));

        start = token_args[1].find('[');
        end   = token_args[1].find(']');
        int target_qubit_index = std::stoi(std::string(token_args[1].substr(start+1, end - start - 1)));

        gate_applications.push_back(
            std::make_tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>(
                GateName::X, std::string(reg_name), {target_qubit_index}, {control_qubit_index}, {})
        );
    } else if (gate_name == "rx") {
        std::vector<double> params = parse_params(command);
        std::string_view reg_name = tokens[1].substr(0, tokens[1].find('['));
        int target_qubit_index = parse_qubit_index(tokens[1]);

        gate_applications.push_back(
            std::make_tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>(
                GateName::X, std::string(reg_name), {target_qubit_index}, {}, std::move(params))
        );
    } else if (gate_name == "ry") {
        std::vector<double> params = parse_params(command);
        std::string_view reg_name = tokens[1].substr(0, tokens[1].find('['));
        int target_qubit_index = parse_qubit_index(tokens[1]);

        gate_applications.push_back(
            std::make_tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>(
                GateName::Y, std::string(reg_name), {target_qubit_index}, {}, std::move(params))
        );
    } else if (gate_name == "rzz") {
        // RZZ Gate
        std::vector<double> params = parse_params(command);
        std::string_view reg_name = tokens[1].substr(0, tokens[1].find('['));

        std::vector<std::string_view> token_args = tokenize_line(rem, ',');
        std::size_t start, end;
        start = token_args[0].find('[');
        end   = token_args[0].find(']');
        int control_qubit_index = std::stoi(std::string(token_args[0].substr(start+1, end - start - 1)));

        start = token_args[1].find('[');
        end   = token_args[1].find(']');
        int target_qubit_index = std::stoi(std::string(token_args[1].substr(start+1, end - start - 1)));

        gate_applications.push_back(
            std::make_tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>(
                GateName::Rzz, std::string(reg_name), {target_qubit_index, control_qubit_index}, {}, std::move(params))
        );
    } else if (gate_name == "rz") {
        std::vector<double> params = parse_params(command);
        std::string_view reg_name = tokens[1].substr(0, tokens[1].find('['));
        int target_qubit_index = parse_qubit_index(tokens[1]);

        gate_applications.push_back(
            std::make_tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>(
                GateName::Z, std::string(reg_name), {target_qubit_index}, {}, std::move(params))
        );
    } else if (gate_name == "amp_damp") {
        // Amplitude damping noise, amp_damp(gamma) q[i]. This is not part of OpenQASM 2, it is our own extension.
        // The branch probabilities depend on the statevector, so we only store gamma here.
        std::vector<double> params = parse_params(command);
        if (params.size() != 1) {
            throw std::runtime_error("amp_damp needs exactly one parameter, gamma");
        }
        std::string_view reg_name = tokens[1].substr(0, tokens[1].find('['));
        int target_qubit_index = parse_qubit_index(tokens[1]);

        gate_applications.push_back(
            std::make_tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>(
                GateName::AmplitudeDamping, std::string(reg_name), {target_qubit_index}, {}, std::move(params))
        );
    } else if (gate_name == "u2") {
        // u2(φ, λ) = Rz(λ) · Ry(π/2) · Rz(φ)  [up to global phase]
        std::vector<double> params = parse_params(command);
        std::string_view reg_name = tokens[1].substr(0, tokens[1].find('['));
        int q = parse_qubit_index(tokens[1]);
        double phi    = params[0];
        double lambda = params[1];

        gate_applications.push_back(
            std::make_tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>(
                GateName::Z, std::string(reg_name), {q}, {}, {lambda})
        );
        gate_applications.push_back(
            std::make_tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>(
                GateName::Y, std::string(reg_name), {q}, {}, {M_PI_2})
        );
        gate_applications.push_back(
            std::make_tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>(
                GateName::Z, std::string(reg_name), {q}, {}, {phi})
        );
    } else if (gate_name == "u1") {
        // u1(λ) = Rz(λ)  [up to global phase]
        // The only parameter is λ. We cannot use the u3 branch, because that branch reads the first parameter as θ.
        std::vector<double> params = parse_params(command);
        if (params.size() != 1) {
            throw std::runtime_error("u1 needs exactly one parameter, lambda");
        }
        std::string_view reg_name = tokens[1].substr(0, tokens[1].find('['));
        int q = parse_qubit_index(tokens[1]);

        gate_applications.push_back(
            std::make_tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>(
                GateName::Z, std::string(reg_name), {q}, {}, std::move(params))
        );
    } else if (gate_name == "u3" || gate_name == "u") {
        // u3(θ, φ, λ) = Rz(λ) · Ry(θ) · Rz(φ)  [up to global phase]
        std::vector<double> params = parse_params(command);
        std::string_view reg_name = tokens[1].substr(0, tokens[1].find('['));
        int q = parse_qubit_index(tokens[1]);
        double theta  = (params.size() > 0) ? params[0] : 0.0;
        double phi    = (params.size() > 1) ? params[1] : 0.0;
        double lambda = (params.size() > 2) ? params[2] : 0.0;

        gate_applications.push_back(
            std::make_tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>(
                GateName::Z, std::string(reg_name), {q}, {}, {lambda})
        );
        gate_applications.push_back(
            std::make_tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>(
                GateName::Y, std::string(reg_name), {q}, {}, {theta})
        );
        gate_applications.push_back(
            std::make_tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>(
                GateName::Z, std::string(reg_name), {q}, {}, {phi})
        );
    } else if (command == "measure") {
        instructions.push_back(std::string(line_ref));
    } else if (command == "if") {
        instructions.push_back(std::string(line_ref));
    } else {
        // If we skip an unknown gate, the simulation gives wrong results without an error
        throw std::runtime_error("Unknown QASM command: " + std::string(line_ref));
    }
}

std::vector<std::string> const& QASMParser::get_instructions() {
    return instructions;
}

std::unordered_map<std::string, int> const& QASMParser::get_qregs() {
    return qregs;
}

std::unordered_map<std::string, int> const& QASMParser::get_cregs() {
    return cregs;
}

std::vector<std::tuple<GateName, std::string, std::vector<int>, std::vector<int>, std::vector<double>>> const& QASMParser::get_gate_applications() {
    return gate_applications;
}
