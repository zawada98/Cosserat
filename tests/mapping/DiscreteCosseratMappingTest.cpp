#include <Cosserat/mapping/DiscreteCosseratMapping.h>

#include <gtest/gtest.h>

#include <sofa/component/statecontainer/MechanicalObject.h>
#include <sofa/core/BaseMapping.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/defaulttype/RigidTypes.h>
#include <sofa/defaulttype/VecTypes.h>
#include <sofa/type/Quat.h>

namespace
{
using StrainTypes = sofa::defaulttype::Vec3dTypes;
using RigidTypes = sofa::defaulttype::Rigid3dTypes;
using Mapping = Cosserat::mapping::DiscreteCosseratMapping<
    StrainTypes, RigidTypes, RigidTypes>;
using StrainObject = sofa::component::statecontainer::MechanicalObject<StrainTypes>;
using RigidObject = sofa::component::statecontainer::MechanicalObject<RigidTypes>;
using Vec3 = sofa::type::Vec3d;
using Quat = sofa::type::Quat<SReal>;

struct DiscreteCosseratMappingFixture
{
    StrainObject::SPtr strain = sofa::core::objectmodel::New<StrainObject>();
    RigidObject::SPtr base = sofa::core::objectmodel::New<RigidObject>();
    RigidObject::SPtr frames = sofa::core::objectmodel::New<RigidObject>();
    Mapping::SPtr mapping = sofa::core::objectmodel::New<Mapping>();
    sofa::core::MechanicalParams mparams;

    StrainTypes::VecDeriv strainDirection{
        Vec3(0.31, -0.22, 0.17),
        Vec3(-0.14, 0.27, 0.19),
    };
    RigidTypes::VecDeriv baseDirection{RigidTypes::Deriv()};
    RigidTypes::VecDeriv childForce{3};

    DiscreteCosseratMappingFixture()
    {
        strain->resize(2);
        base->resize(1);
        frames->resize(3);

        {
            auto x = strain->writePositions();
            x.wref()[0] = Vec3(0.18, -0.11, 0.07);
            x.wref()[1] = Vec3(-0.09, 0.16, 0.13);
        }
        {
            auto x = base->writePositions();
            x.wref()[0] = RigidTypes::Coord(
                Vec3(0.12, -0.08, 0.04),
                Quat::fromEuler(0.13, -0.09, 0.07));
        }

        baseDirection[0].getLinear() = Vec3(0.08, -0.04, 0.06);
        baseDirection[0].getAngular() = Vec3(-0.12, 0.09, 0.05);

        childForce[0].getLinear() = Vec3(1.2, -0.7, 0.4);
        childForce[0].getAngular() = Vec3(-0.3, 0.8, 0.2);
        childForce[1].getLinear() = Vec3(-0.6, 0.5, 1.1);
        childForce[1].getAngular() = Vec3(0.7, -0.2, 0.4);
        childForce[2].getLinear() = Vec3(0.9, 0.3, -0.8);
        childForce[2].getAngular() = Vec3(-0.1, 0.6, -0.5);

        EXPECT_TRUE(mapping->findData("curv_abs_input")->read("0 0.4 0.9"));
        EXPECT_TRUE(mapping->findData("curv_abs_output")->read("0.1 0.4 0.8"));
        mapping->addInputModel1(strain.get());
        mapping->addInputModel2(base.get());
        mapping->addOutputModel(frames.get());
        mapping->init();

        strain->writeDx().wref() = strainDirection;
        base->writeDx().wref() = baseDirection;
        frames->writeForces().wref() = childForce;
        mparams.setKFactor(0.73);
    }

    sofa::core::BaseMapping* asBaseMapping() const
    {
        return static_cast<sofa::core::BaseMapping*>(mapping.get());
    }

    void propagatePositions()
    {
        asBaseMapping()->apply(&mparams,
            sofa::core::vec_id::write_access::position,
            sofa::core::vec_id::read_access::position);
    }

    void backProjectForce()
    {
        strain->writeForces().wref().assign(strain->getSize(), StrainTypes::Deriv());
        base->writeForces().wref().assign(base->getSize(), RigidTypes::Deriv());
        asBaseMapping()->applyJT(&mparams,
            sofa::core::vec_id::write_access::force,
            sofa::core::vec_id::read_access::force);
    }
};

template<class Vector>
void expectVectorNear(const Vector& actual, const Vector& expected, SReal tolerance)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i)
        for (std::size_t c = 0; c < actual[i].size(); ++c)
            EXPECT_NEAR(actual[i][c], expected[i][c], tolerance)
                << "dof=" << i << ", component=" << c;
}

}

TEST(DiscreteCosseratMapping, ApplyDJTMatchesCenteredDifferenceOfApplyJT)
{
    DiscreteCosseratMappingFixture fixture;
    fixture.propagatePositions();
    const auto framesBefore = fixture.frames->readPositions().ref();

    fixture.strain->writeForces().wref().assign(
        fixture.strain->getSize(), StrainTypes::Deriv());
    fixture.base->writeForces().wref().assign(
        fixture.base->getSize(), RigidTypes::Deriv());
    fixture.mapping->applyDJT(
        &fixture.mparams,
        sofa::core::vec_id::write_access::force,
        sofa::core::vec_id::read_access::force);
    const auto actualStrain = fixture.strain->readForces().ref();
    const auto actualBase = fixture.base->readForces().ref();

    // applyDJT must not change positions or leave its perturbed SE(3) caches
    // observable by the rest of the simulation.
    expectVectorNear(fixture.frames->readPositions().ref(), framesBefore, 0.0);

    constexpr SReal h = 2e-6;
    const auto strainPosition = fixture.strain->readPositions().ref();
    const auto basePosition = fixture.base->readPositions().ref();

    auto strainPlus = strainPosition;
    auto basePlus = basePosition;
    auto strainMinus = strainPosition;
    auto baseMinus = basePosition;
    for (std::size_t i = 0; i < strainPlus.size(); ++i)
    {
        strainPlus[i] += fixture.strainDirection[i] * h;
        strainMinus[i] += fixture.strainDirection[i] * -h;
    }
    for (std::size_t i = 0; i < basePlus.size(); ++i)
    {
        basePlus[i] += fixture.baseDirection[i] * h;
        baseMinus[i] += fixture.baseDirection[i] * -h;
    }

    fixture.strain->writePositions().wref() = strainPlus;
    fixture.base->writePositions().wref() = basePlus;
    fixture.propagatePositions();
    fixture.backProjectForce();
    const auto strainForcePlus = fixture.strain->readForces().ref();
    const auto baseForcePlus = fixture.base->readForces().ref();

    fixture.strain->writePositions().wref() = strainMinus;
    fixture.base->writePositions().wref() = baseMinus;
    fixture.propagatePositions();
    fixture.backProjectForce();
    const auto strainForceMinus = fixture.strain->readForces().ref();
    const auto baseForceMinus = fixture.base->readForces().ref();

    StrainTypes::VecDeriv expectedStrain(strainForcePlus.size());
    RigidTypes::VecDeriv expectedBase(baseForcePlus.size());
    const SReal scale = fixture.mparams.kFactor() / (2.0 * h);
    for (std::size_t i = 0; i < expectedStrain.size(); ++i)
        expectedStrain[i] = (strainForcePlus[i] - strainForceMinus[i]) * scale;
    for (std::size_t i = 0; i < expectedBase.size(); ++i)
        expectedBase[i] = (baseForcePlus[i] - baseForceMinus[i]) * scale;

    expectVectorNear(actualStrain, expectedStrain, 2e-7);
    expectVectorNear(actualBase, expectedBase, 2e-7);

    fixture.strain->writePositions().wref() = strainPosition;
    fixture.base->writePositions().wref() = basePosition;
    fixture.propagatePositions();
}

TEST(DiscreteCosseratMapping, ApplyJTIsTransposeOfApplyJ)
{
    DiscreteCosseratMappingFixture fixture;
    fixture.propagatePositions();
    fixture.strain->writeVelocities().wref() = fixture.strainDirection;
    fixture.base->writeVelocities().wref() = fixture.baseDirection;
    fixture.asBaseMapping()->applyJ(
        &fixture.mparams,
        sofa::core::vec_id::write_access::velocity,
        sofa::core::vec_id::read_access::velocity);

    fixture.backProjectForce();
    SReal childPower = 0.0;
    for (std::size_t i = 0; i < fixture.childForce.size(); ++i)
        for (std::size_t c = 0; c < fixture.childForce[i].size(); ++c)
            childPower += fixture.childForce[i][c] *
                          fixture.frames->readVelocities().ref()[i][c];

    SReal parentPower = 0.0;
    const auto& strainForce = fixture.strain->readForces().ref();
    const auto& baseForce = fixture.base->readForces().ref();
    for (std::size_t i = 0; i < strainForce.size(); ++i)
        for (std::size_t c = 0; c < strainForce[i].size(); ++c)
            parentPower += strainForce[i][c] * fixture.strainDirection[i][c];
    for (std::size_t i = 0; i < baseForce.size(); ++i)
        for (std::size_t c = 0; c < baseForce[i].size(); ++c)
            parentPower += baseForce[i][c] * fixture.baseDirection[i][c];

    EXPECT_NEAR(parentPower, childPower, 2e-12);
}
