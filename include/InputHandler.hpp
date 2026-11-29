#pragma once
#include <SFML/Window/Keyboard.hpp>
#include <memory>

#include "Action.hpp"
#include "Command.hpp"
#include "CommandQueue.hpp"

// ─── InputHandler ─────────────────────────────────────────────────────────────
// Translates live keyboard state into Command objects (Command pattern). The
// commands are executed against an ActionCollector, which folds them into the
// same composite action id the AI uses, so a human and an AI drive Simulation::step
// through exactly the same interface.
struct InputHandler {
    // Arrow keys = direction; X = sonar; Space = dash (sonar wins if both are held).
    static int pollCompositeAction() noexcept {
        int dir = kActionIdle;
        if (sf::Keyboard::isKeyPressed(sf::Keyboard::Up))         dir = 0;
        else if (sf::Keyboard::isKeyPressed(sf::Keyboard::Down))  dir = 1;
        else if (sf::Keyboard::isKeyPressed(sf::Keyboard::Left))  dir = 2;
        else if (sf::Keyboard::isKeyPressed(sf::Keyboard::Right)) dir = 3;
        const bool sonar = sf::Keyboard::isKeyPressed(sf::Keyboard::X);
        const bool dash  = sf::Keyboard::isKeyPressed(sf::Keyboard::Space);
        return encodeAction(dir, dash, sonar);
    }

    // Command factory: pushes the commands for a composite action.
    static void pushCommands(CommandQueue& queue, int composite) {
        const DecodedAction a = decodeAction(composite);
        if (a.direction < 4) queue.push(std::make_unique<MoveCommand>(a.direction));
        else                 queue.push(std::make_unique<IdleCommand>());
        if (a.sonar)         queue.push(std::make_unique<SonarCommand>());
        else if (a.dash)     queue.push(std::make_unique<DashCommand>());
    }

    static void pollAndQueue(CommandQueue& queue) { pushCommands(queue, pollCompositeAction()); }
};

// Receiver of the commands: records what was requested during one tick.
class ActionCollector final : public ICommandTarget {
public:
    void move(int baseDir) override { m_dir = baseDir; }
    void dash() override            { m_dash = true; }
    void triggerSonar() override    { m_sonar = true; }
    void idle() override            { m_dir = kActionIdle; }

    int  takeAction() noexcept {
        const int a = encodeAction(m_dir, m_dash, m_sonar);
        m_dir = kActionIdle; m_dash = m_sonar = false;
        return a;
    }
private:
    int  m_dir = kActionIdle;
    bool m_dash = false, m_sonar = false;
};
