// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

/// Per-round settlement of federated contribution values (fixed-point, scale 1e6).
/// Phase 1: the aggregator commits the hash of the round's client updates; the sampling seed is the hash of the
/// next block, so it is fixed only after the updates are committed.
/// Phase 2a (direct): the aggregator posts all n values; the contract checks budget balance (sum == gain) and credits them.
/// Phase 2b (Merkle): the aggregator posts a Merkle root of (client, value) leaves; each client claims with a proof.
contract RewardLedger {
    address public immutable server;
    mapping(address => int256) public credit;
    mapping(uint256 => bytes32) public updatesRoot;
    mapping(uint256 => uint256) public commitBlock;
    mapping(uint256 => bytes32) public seedOf;
    mapping(uint256 => bytes32) public valuesDigest;
    mapping(uint256 => bytes32) public valueRoot;
    mapping(uint256 => mapping(address => bool)) public claimed;

    event UpdatesCommitted(uint256 indexed round, bytes32 root);
    event RoundSettled(uint256 indexed round, bytes32 seed, int256 gain);

    constructor() { server = msg.sender; }

    modifier onlyServer() { require(msg.sender == server, "server"); _; }

    function commitUpdates(uint256 round, bytes32 root) external onlyServer {
        require(commitBlock[round] == 0, "committed");
        updatesRoot[round] = root;
        commitBlock[round] = block.number;
        emit UpdatesCommitted(round, root);
    }

    function _seed(uint256 round) internal returns (bytes32 s) {
        uint256 b = commitBlock[round];
        require(b != 0 && block.number > b + 1, "seed not ready");
        s = keccak256(abi.encodePacked(blockhash(b + 1), round));
        seedOf[round] = s;
    }

    function settleRound(uint256 round, address[] calldata clients, int256[] calldata values, int256 gain)
        external onlyServer
    {
        require(valuesDigest[round] == 0 && valueRoot[round] == 0, "settled");
        require(clients.length == values.length, "len");
        int256 sum;
        for (uint256 i = 0; i < values.length; i++) {
            sum += values[i];
            credit[clients[i]] += values[i];
        }
        require(sum == gain, "budget balance");
        bytes32 s = _seed(round);
        valuesDigest[round] = keccak256(abi.encode(clients, values));
        emit RoundSettled(round, s, gain);
    }

    function commitValueRoot(uint256 round, bytes32 root, int256 gain) external onlyServer {
        require(valuesDigest[round] == 0 && valueRoot[round] == 0, "settled");
        bytes32 s = _seed(round);
        valueRoot[round] = root;
        emit RoundSettled(round, s, gain);
    }

    function claim(uint256 round, int256 value, bytes32[] calldata proof) external {
        require(!claimed[round][msg.sender], "claimed");
        bytes32 h = keccak256(abi.encodePacked(msg.sender, value));
        for (uint256 i = 0; i < proof.length; i++) {
            bytes32 p = proof[i];
            h = h < p ? keccak256(abi.encodePacked(h, p)) : keccak256(abi.encodePacked(p, h));
        }
        require(h == valueRoot[round], "proof");
        claimed[round][msg.sender] = true;
        credit[msg.sender] += value;
    }
}
